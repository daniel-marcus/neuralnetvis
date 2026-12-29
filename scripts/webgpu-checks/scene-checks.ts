import * as tf from "@tensorflow/tfjs"
import * as THREE from "three/webgpu"
import { normalize, normalizeSequence } from "@/data/utils"
import { uploadActivations } from "@/model/upload-activations"
import { RMSNormalization } from "@/model/layers/rms-normalization"
import { RotaryGroupQueryAttention } from "@/model/layers/rotary-group-query-attention"
import { createActivationSource } from "@/model/activation-source"
import { SceneActivations } from "@/model/scene-activations"
import { ActivationsPage } from "@/neuron-layers/activations-page"
import { isWebGPUBackend, type TypedWebGPUBackend } from "@/utils/webgpu"
import type { NeuronLayer } from "@/neuron-layers"
import type { Log } from "./checks"

// SceneActivations: after every change of the text, the buffers of the scene have to give the same colors as a full
// forward pass with normalizeSequence. ActivationsPage: relies on private behavior of three.js (its own buffer is used)

const [VOCAB, SEQ_LEN, DIM] = [50, 100, 64]

function createDecoder() {
  const input = tf.input({ shape: [SEQ_LEN], dtype: "int32" })
  const apply = (layer: tf.layers.Layer, x: tf.SymbolicTensor | tf.SymbolicTensor[]) =>
    layer.apply(x) as tf.SymbolicTensor
  let x = apply(tf.layers.embedding({ inputDim: VOCAB, outputDim: DIM }), input)
  for (let i = 0; i < 2; i++) {
    const h = apply(RMSNormalization.constructorFunc({}), x)
    const attention = RotaryGroupQueryAttention.constructorFunc({
      headDim: 16,
      numQueryHeads: 4,
      numKeyValueHeads: 2,
    })
    const attended = attention.apply([h, h], { useCausalMask: true }) as tf.SymbolicTensor
    x = apply(tf.layers.add(), [x, attended])
    const up = apply(tf.layers.dense({ units: 2 * DIM, activation: "swish" }), x)
    x = apply(tf.layers.add(), [x, apply(tf.layers.dense({ units: DIM }), up)])
  }
  return tf.model({
    inputs: input,
    outputs: apply(tf.layers.dense({ units: VOCAB, activation: "softmax" }), x),
  })
}

// the hidden layers in two pages, as in neuron-layers/layers.ts
function createLayers(model: tf.LayersModel) {
  const scales = new ActivationsPage(model.layers.length, "check_scales", "activationScales")
  const hidden = model.layers.slice(1, -1)
  const getUnits = (l: tf.layers.Layer) => SEQ_LEN * (l.outputShape[2] as number)
  const half = Math.ceil(hidden.length / 2)
  return [hidden.slice(0, half), hidden.slice(half)].flatMap((tfLayers, pageIdx) => {
    const size = tfLayers.reduce((sum, l) => sum + getUnits(l), 0)
    const page = new ActivationsPage(size, `check_${pageIdx}`, "activations")
    let offset = 0
    return tfLayers.map((tfLayer) => {
      const bufferOffset = offset
      offset += getUnits(tfLayer)
      const index = model.layers.indexOf(tfLayer)
      const numNeurons = getUnits(tfLayer)
      return { layerPos: "hidden", index, tfLayer, page, scales, bufferOffset, numNeurons }
    })
  }) as unknown as NeuronLayer[]
}

async function readBuffer(device: GPUDevice, source: GPUBuffer) {
  const { COPY_DST, MAP_READ } = GPUBufferUsage
  const target = device.createBuffer({ size: source.size, usage: COPY_DST | MAP_READ })
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(source, 0, target, 0, source.size)
  device.queue.submit([encoder.finish()])
  await target.mapAsync(GPUMapMode.READ)
  const values = new Float32Array(target.getMappedRange().slice(0))
  target.destroy()
  return values
}

type Check = (name: string, ok: boolean, info?: string) => void

// the normalized values of a layer are copied into its slot of the shared buffer, only there
async function checkGpuCopy(backend: TypedWebGPUBackend, check: Check) {
  const [bufferOffset, numNeurons] = [400, 500]
  const page = new ActivationsPage(1000, "check_copy", "activations")
  page.createGpuBuffer(backend)
  const buffer = backend.get(page.attribute)!.buffer!
  backend.device.queue.writeBuffer(buffer, 0, new Float32Array(page.size).fill(7))
  const layer = { page, bufferOffset, numNeurons, meshRefs: [] } as unknown as NeuronLayer
  const normalized = tf.tidy(() => normalize(tf.randomNormal([1, numNeurons])))

  const { numTensors } = tf.memory()
  const downloaded = await uploadActivations({ backend, normalized, layer })
  check("no download", !downloaded)
  check("no tensors left", tf.memory().numTensors === numTensors)
  const values = await readBuffer(backend.device, buffer)
  const expected = new Float32Array(page.size).fill(7)
  expected.set((await normalized.data()) as Float32Array, bufferOffset)
  const isSame = (start: number, end?: number) =>
    values.subarray(start, end).every((v, i) => v === expected[start + i])
  const slotEnd = bufferOffset + numNeurons
  check("values in the slot of the layer", isSame(bufferOffset, slotEnd))
  check("other layers untouched", isSame(0, bufferOffset) && isSame(slotEnd))

  normalized.dispose()
  page.dispose()
}

// as used by ActivationUpdater: writes the hidden layers with SceneActivations and returns the output layer
async function checkSceneSource(
  model: tf.LayersModel,
  hidden: NeuronLayer[],
  backend: TypedWebGPUBackend,
  check: Check,
) {
  const index = model.layers.length - 1
  const outputLayer = { layerPos: "output", index, tfLayer: model.layers[index] } as NeuronLayer
  const layers = [...hidden, outputLayer]
  const source = createActivationSource({ model, layers, backend, isNextToken: true })
  check("source: all layers at once", source.updatesAllLayers)
  const seqPos = 69 // more than a chunk
  const X = Array.from({ length: SEQ_LEN }, (_, i) => (i <= seqPos ? (i * 3 + 1) % VOCAB : 0))
  const sample = { index: 0, X, xTensor: tf.tensor2d([X], [1, SEQ_LEN], "int32") }

  const aborted = await source.compute(sample, layers, { seqPos, shouldAbort: () => true })
  check("source: aborted", aborted === undefined)
  const computed = await source.compute(sample, layers, { seqPos })
  check(
    "source: only the output layer",
    computed?.length === 1 && computed[0].layer === outputLayer,
  )
  const { tensor } = computed![0]
  const diff = tf.tidy(() => {
    const expected = (model.predict(sample.xTensor) as tf.Tensor).slice([0, seqPos], [1, 1])
    return tensor
      .sub(expected.reshape([1, VOCAB]))
      .abs()
      .max()
  })
  const [maxDiff] = await diff.data()
  check("source: prediction at the last token", maxDiff < 1e-4, `diff ${maxDiff.toExponential(1)}`)
  tf.dispose([tensor, diff])

  const { numTensors } = tf.memory()
  const none = await source.compute(sample, hidden, { seqPos })
  const isEmpty = none?.length === 0 && tf.memory().numTensors === numTensors
  check("source: output not requested", isEmpty)
  source.dispose()
  sample.xTensor.dispose()
}

export async function runSceneChecks(log: Log) {
  const result = { passed: 0, failed: [] as string[] }
  const check: Check = (name, ok, info = "") => {
    if (ok) result.passed++
    else result.failed.push(name)
    log(`  ${ok ? "ok  " : "FAIL"} ${name}${info && `: ${info}`}`)
  }
  const { device } = tf.backend() as unknown as { device: GPUDevice }
  const renderer = new THREE.WebGPURenderer({ device })
  await renderer.init()
  if (!isWebGPUBackend(renderer.backend)) throw new Error("no WebGPU renderer")
  const backend: TypedWebGPUBackend = renderer.backend

  log("[ActivationsPage]")
  const page = new ActivationsPage(1000, "check", "activations")
  page.createGpuBuffer(backend)
  const buffer = backend.get(page.attribute)?.buffer
  const { createStorageAttribute } = backend as unknown as {
    createStorageAttribute: (a: THREE.BufferAttribute) => void
  }
  createStorageAttribute.call(backend, page.attribute)
  check("three.js uses the existing buffer", backend.get(page.attribute)?.buffer === buffer)
  check("size", buffer?.size === 4000)
  check("no JS array", page.attribute.array.length === 0)
  page.dispose()
  check("dispose", !backend.get(page.attribute)?.buffer)

  log("[uploadActivations]")
  await checkGpuCopy(backend, check)

  log("[SceneActivations]")
  const model = createDecoder()
  const layers = createLayers(model)
  const reference = tf.model({
    inputs: model.inputs,
    outputs: model.layers.map((l) => l.output as tf.SymbolicTensor),
  })
  let scene = new SceneActivations(model, layers, backend)
  const text = Array.from({ length: SEQ_LEN }, (_, i) => (i * i + 3) % VOCAB)
  const other = text.map((t) => (t + 7) % VOCAB)
  const steps: [string, number[]][] = [
    ["prompt", text.slice(0, 5)],
    ["1 token", text.slice(0, 6)],
    ["3 tokens", text.slice(0, 9)],
    ["more than a chunk", text.slice(0, 90)],
    ["same text", text.slice(0, 90)],
    ["other, shorter text", other.slice(0, 12)],
    ["1 token after it", other.slice(0, 13)],
    ["new buffers", other.slice(0, 14)],
    ["full length", text],
    ["new instance, shorter text", other.slice(0, 10)],
  ]
  const compare = async (tokens: number[]) => {
    const output = (await scene.update(tokens))!
    const padded = [...tokens, ...Array(SEQ_LEN - tokens.length).fill(0)]
    const input = tf.tensor2d([padded], [1, SEQ_LEN], "int32")
    const expected = reference.predict(input) as tf.Tensor[]
    const scales = await readBuffer(device, backend.get(layers[0].scales.attribute)!.buffer!)
    let [maxDiff, maxPadding] = [0, 0]
    for (const layer of layers) {
      const values = await readBuffer(device, backend.get(layer.page.attribute)!.buffer!)
      const raw = values.subarray(layer.bufferOffset, layer.bufferOffset + layer.numNeurons)
      const normalized = tf.tidy(() => normalizeSequence(expected[layer.index], tokens.length))
      const exp = await normalized.data()
      normalized.dispose()
      const numText = (layer.numNeurons / SEQ_LEN) * tokens.length
      for (let i = 0; i < raw.length; i++) {
        // as normalizedActivation in materials.ts
        if (i < numText)
          maxDiff = Math.max(maxDiff, Math.abs(Math.tanh(raw[i] / scales[layer.index]) - exp[i]))
        else maxPadding = Math.max(maxPadding, Math.abs(raw[i]))
      }
    }
    const outputDiff = tf.tidy(() =>
      output
        .sub(expected.at(-1)!.slice([0, tokens.length - 1], [1, 1]))
        .abs()
        .max(),
    )
    const [diff] = await outputDiff.data()
    tf.dispose([input, output, outputDiff, expected])
    return { ok: maxDiff < 1e-4 && maxPadding === 0 && diff < 1e-4, maxDiff, maxPadding, diff }
  }
  let numTensors = 0
  for (const [name, tokens] of steps) {
    if (name === "new buffers") for (const l of layers) l.page.dispose() // e.g. scene closed and opened
    if (name.startsWith("new instance")) {
      scene.dispose() // e.g. hidden layers hidden and shown again: same buffers
      scene = new SceneActivations(model, layers, backend)
    }
    const { ok, maxDiff, maxPadding, diff } = await compare(tokens)
    check(
      name,
      ok,
      `diff ${maxDiff.toExponential(1)}, output ${diff.toExponential(1)}, padding ${maxPadding}`,
    )
    if (name === "prompt") numTensors = tf.memory().numTensors
  }
  check("no tensors left per update", tf.memory().numTensors === numTensors)

  await checkSceneSource(model, layers, backend, check)

  scene.dispose()
  check("disposed", (await scene.update(text)) === undefined)
  for (const l of layers) l.page.dispose()
  layers[0].scales.dispose()
  model.dispose()
  return result
}
