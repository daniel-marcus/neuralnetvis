import * as tf from "@tensorflow/tfjs"
import * as THREE from "three/webgpu"
import { normalize, normalizeSequence, SEQUENCE_CONTRAST } from "@/data/utils"
import { uploadActivations } from "@/model/upload-activations"
import { RMSNormalization } from "@/model/layers/rms-normalization"
import { RotaryGroupQueryAttention } from "@/model/layers/rotary-group-query-attention"
import { createActivationSource } from "@/model/activation-source"
import { SceneActivations } from "@/model/scene-activations"
import { SceneTap } from "@/model/scene-tap"
import { getStartSlotIndex } from "@/model/scene-writer"
import { TfjsTokenModel } from "@/agent/backends/tfjs"
import { ActivationsPage } from "@/neuron-layers/activations-page"
import { isWebGPUBackend, type TypedWebGPUBackend } from "@/utils/webgpu"
import type { NeuronLayer } from "@/neuron-layers"
import type { Log } from "./checks"

// SceneActivations: after every change of the text, the buffers of the scene have to give the same colors as a full
// forward pass with normalizeSequence. ActivationsPage: relies on private behavior of three.js (its own buffer is used)

const [VOCAB, SEQ_LEN, DIM] = [50, 100, 64]
const MAX_PAGE_UNITS = (128 * 1024 * 1024) / 4

function createDecoder(length = SEQ_LEN) {
  const input = tf.input({ shape: [length], dtype: "int32" })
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
    // a separate softmax layer: TfjsTokenModel samples from the logits on the GPU
    outputs: apply(
      tf.layers.activation({ activation: "softmax" }),
      apply(tf.layers.dense({ units: VOCAB }), x),
    ),
  })
}

// the hidden layers in pages, as in neuron-layers/layers.ts
export function createLayers(model: tf.LayersModel) {
  const scales = new ActivationsPage(model.layers.length + 1, "check_scales", "activationScales")
  const seqLen = model.inputs[0].shape[1]!
  const hidden = model.layers.slice(1, -1).filter((l) => l.getClassName() !== "ZeroPadding1D")
  const getUnits = (l: tf.layers.Layer) => seqLen * (l.outputShape[2] as number)
  const total = hidden.reduce((sum, l) => sum + getUnits(l), 0)
  const maxUnits = Math.min(Math.ceil(total / 2), MAX_PAGE_UNITS) // at least two
  const pages: tf.layers.Layer[][] = [[]]
  let pageUnits = 0
  for (const l of hidden) {
    if (pageUnits && pageUnits + getUnits(l) > maxUnits) {
      pages.push([])
      pageUnits = 0
    }
    pages.at(-1)!.push(l)
    pageUnits += getUnits(l)
  }
  return pages.flatMap((tfLayers, pageIdx) => {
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

// the chat generates, the scene shows the last positions of a text that is longer than its buffers
async function checkSceneTap(
  model: tf.LayersModel,
  layers: NeuronLayer[],
  backend: TypedWebGPUBackend,
  check: Check,
) {
  const longModel = createDecoder(2 * SEQ_LEN)
  longModel.setWeights(model.getWeights())
  const reference = tf.model({
    inputs: longModel.inputs,
    outputs: layers.map((l) => longModel.layers[l.index].output as tf.SymbolicTensor),
  })
  for (const l of layers) l.page.dispose() // empty buffers
  const shown = { tokens: [] as number[] }
  const tap = new SceneTap(model, layers, backend, {
    onText: (tokens) => (shown.tokens = tokens),
  })
  const tokenModel = new TfjsTokenModel(model)
  const generate = async (prompt: number[], maxTokens: number) => {
    const tokens: number[] = []
    for await (const token of tokenModel.generate(prompt, { maxTokens, keepPrompt: true }))
      tokens.push(token)
    return tokens
  }
  const compare = async (name: string, text: number[], start: number) => {
    const expected = tf.tidy(() => {
      const padded = [...text, ...Array(2 * SEQ_LEN - text.length).fill(0)]
      return reference.predict(tf.tensor2d([padded], undefined, "int32")) as tf.Tensor[]
    })
    const scales = await readBuffer(
      backend.device,
      backend.get(layers[0].scales.attribute)!.buffer!,
    )
    const startSlot = scales[getStartSlotIndex(layers[0])]
    let [maxDiff, maxRest, maxScaleError] = [0, 0, 0]
    for (const [i, layer] of layers.entries()) {
      const values = await readBuffer(backend.device, backend.get(layer.page.attribute)!.buffer!)
      const exp = await expected[i].data()
      const units = layer.numNeurons / SEQ_LEN
      let sum = 0
      for (let row = 0; row < SEQ_LEN; row++) {
        const slot = (startSlot + row) % SEQ_LEN // as in materials.ts
        for (let j = 0; j < units; j++) {
          const value = values[layer.bufferOffset + slot * units + j]
          const position = start + row
          if (position < text.length) {
            maxDiff = Math.max(maxDiff, Math.abs(value - exp[position * units + j]))
            sum += Math.abs(value)
          } else maxRest = Math.max(maxRest, Math.abs(value))
        }
      }
      // an estimate from the tokens so far, see SceneWriter
      const mean = sum / ((text.length - start) * units)
      const ratio = scales[layer.index] / (SEQUENCE_CONTRAST * mean)
      maxScaleError = Math.max(maxScaleError, Math.abs(Math.log(ratio)))
    }
    tf.dispose(expected)
    const isOk = maxDiff < 1e-3 && maxRest === 0 && startSlot === start % SEQ_LEN
    const info = `diff ${maxDiff.toExponential(1)}, rest ${maxRest}, start slot ${startSlot}`
    check(`tap: ${name}`, isOk, info)
    check(`tap: scales, ${name}`, maxScaleError < 0.5, `max. log ratio ${maxScaleError.toFixed(2)}`)
  }

  const prompt = Array.from({ length: 130 }, (_, i) => (i * i + 3) % VOCAB)
  const expectedAnswer = await generate(prompt, 40)
  tokenModel.reset()
  tokenModel.setTap(tap)
  const answer = await generate(prompt, 40)
  check("tap: same answer", answer.join() === expectedAnswer.join())
  const text = [...prompt, ...answer.slice(0, -1)] // the last token was not computed
  await compare("over the end of the buffer", text, text.length - SEQ_LEN)
  await new Promise((r) => setTimeout(r, 300)) // the throttled update
  check("tap: shown tokens", shown.tokens.join() === text.slice(-SEQ_LEN).join())
  // from the kept prompt: the answer has overwritten the positions up to 68
  const next = [...prompt, (answer[0] + 1) % VOCAB, 5]
  await generate(next, 1)
  await compare("another continuation", next, text.length - SEQ_LEN)

  // the scene is opened again: a new tap with empty buffers
  tap.dispose()
  for (const l of layers) l.page.dispose()
  const newTap = new SceneTap(model, layers, backend)
  tokenModel.setTap(newTap)
  await tokenModel.replay()
  await compare("replayed", next, next.length - SEQ_LEN)

  // a new conversation, right after an answer: its last update must not come back
  await generate(next, 3)
  tokenModel.reset()
  await new Promise((r) => setTimeout(r, 300))
  let maxValue = 0
  for (const layer of layers) {
    const values = await readBuffer(backend.device, backend.get(layer.page.attribute)!.buffer!)
    const { bufferOffset, numNeurons } = layer
    for (const v of values.subarray(bufferOffset, bufferOffset + numNeurons))
      maxValue = Math.max(maxValue, Math.abs(v))
  }
  check("tap: cleared", maxValue === 0, `max. ${maxValue}`)
  await generate(prompt.slice(0, 20), 1)
  await compare("after clearing", prompt.slice(0, 20), 0)

  tokenModel.dispose({ keepModel: true })
  newTap.dispose()
  longModel.dispose()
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

  await checkSceneTap(model, layers, backend, check)

  scene.dispose()
  check("disposed", (await scene.update(text)) === undefined)
  for (const l of layers) l.page.dispose()
  layers[0].scales.dispose()
  model.dispose()
  return result
}
