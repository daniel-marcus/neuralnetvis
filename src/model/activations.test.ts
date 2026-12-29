import { describe, it, expect, vi, afterEach } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { getActivations, getLayersToUpdate } from "./activations"
import { normalizeForLayer } from "./normalize-layer"
import { createActivationSource } from "./activation-source"
import { getSingleOutput } from "./get-layer-activations"
import { getTokenAttribution } from "./token-attribution"
import { MultiHeadAttention } from "./layers/multi-head-attention"
import { normalize, normalizeSequence } from "@/data/utils"
import { ActivationsPage } from "@/neuron-layers/activations-page"
import { getLayerValues } from "@/neuron-layers/layers"
import type Backend from "three/src/renderers/common/Backend.js"
import type { Sample } from "@/data"
import type { TokenizerType } from "@/data/tokenizer"
import type { NeuronLayer } from "@/neuron-layers"

// The GPU copy needs WebGPU: see scripts/webgpu-checks/scene-checks.ts. Here: the CPU fallback
const cpuBackend = {} as Backend

const apply = (layer: tf.layers.Layer, x: tf.SymbolicTensor) => layer.apply(x) as tf.SymbolicTensor

// all layers in a single page, as in neuron-layers/layers.ts. isSeqOutput: only the current position of the output
function createLayers(model: tf.LayersModel, isSeqOutput = false) {
  const last = model.layers.length - 1
  const sizes = model.layers.map(({ outputShape }, i) => {
    const dims = (outputShape as number[]).slice(1)
    return isSeqOutput && i === last ? dims.at(-1)! : dims.reduce((a, b) => a * b, 1)
  })
  const total = sizes.reduce((a, b) => a + b)
  const page = new ActivationsPage(total, "test", "activations")
  let offset = 0
  return model.layers.map((tfLayer, index) => {
    const bufferOffset = offset
    offset += sizes[index]
    return {
      lid: tfLayer.name,
      index,
      layerPos: index === 0 ? "input" : index === last ? "output" : "hidden",
      tfLayer,
      numNeurons: sizes[index],
      hasColorChannels: false,
      page,
      bufferOffset,
      meshRefs: [{ current: null }],
    } as unknown as NeuronLayer
  })
}

const createSource = (model: tf.LayersModel, isNextToken = false) =>
  createActivationSource({ model, layers: createLayers(model), backend: cpuBackend, isNextToken })

const createSample = (X: number[], shape: number[], dtype?: "int32"): Sample => ({
  index: 0,
  X,
  xTensor: tf.tensor(X, shape, dtype),
})

const predictAll = (model: tf.LayersModel, x: tf.Tensor) =>
  tf
    .model({ inputs: model.inputs, outputs: model.layers.map(getSingleOutput) })
    .predict(x) as tf.Tensor[]

function expectClose(actual: ArrayLike<number> | undefined, expected: ArrayLike<number>) {
  expect(actual?.length).toBe(expected.length)
  for (let i = 0; i < expected.length; i++) expect(actual![i]).toBeCloseTo(expected[i], 4)
}

afterEach(() => vi.restoreAllMocks())

describe("normalizeForLayer", () => {
  const createLayer = (props: Partial<NeuronLayer> = {}, activation: "relu" | "softmax" = "relu") =>
    ({
      tfLayer: tf.layers.dense({ units: 2, activation }),
      layerPos: "hidden",
      hasColorChannels: false,
      ...props,
    }) as NeuronLayer

  it("scales to [-1, 1] by the largest absolute value", () => {
    const actTensor = tf.tensor2d([[1, -4, 2]])
    const result = normalizeForLayer({ actTensor, layer: createLayer() })
    expectClose(result.dataSync(), [0.25, -1, 0.5])
  })

  it("keeps the probabilities of a softmax", () => {
    const actTensor = tf.tensor2d([[0.2, 0.8]])
    const result = normalizeForLayer({ actTensor, layer: createLayer({}, "softmax") })
    expectClose(result.dataSync(), [0.2, 0.8])
  })

  describe("regression", () => {
    const actTensor = tf.tensor2d([[3, 10]])
    // z-scores: 2 and -1
    const layerStats = { mean: new Float32Array([1, 12]), std: new Float32Array([1, 2]) }

    it("scales hidden layers per neuron", () => {
      const layer = createLayer()
      const result = normalizeForLayer({ actTensor, layer, isRegression: true, layerStats })
      expectClose(result.dataSync(), [1, -0.5])
    })

    it("doesn't use the stats for other layers", () => {
      const layer = createLayer({ layerPos: "output" })
      const result = normalizeForLayer({ actTensor, layer, isRegression: true, layerStats })
      expectClose(result.dataSync(), [0.3, 1])
    })

    it("works without stats, they are loaded later", () => {
      const result = normalizeForLayer({ actTensor, layer: createLayer(), isRegression: true })
      expectClose(result.dataSync(), [0.3, 1])
    })
  })

  it("scales sequences by the positions of the text, without the padding", () => {
    const actTensor = tf.tensor3d([
      [
        [1, -2],
        [3, 4],
        [100, 100],
      ],
    ])
    const result = normalizeForLayer({ actTensor, layer: createLayer(), numPositions: 2 })
    const scale = 8 * 2.5 // SEQUENCE_CONTRAST * mean absolute value
    expectClose(
      result.dataSync(),
      [1, -2, 3, 4, 100, 100].map((v) => Math.tanh(v / scale)),
    )
  })

  describe("color images", () => {
    const layer = createLayer({ layerPos: "input", hasColorChannels: true })

    it("puts the channels first", () => {
      const actTensor = tf.tensor4d([0.1, 0.2, 0.3, 0.4, 0.5, 1], [1, 1, 2, 3]) // 2 pixels
      const result = normalizeForLayer({ actTensor, layer })
      expectClose(result.dataSync(), [0.1, 0.4, 0.2, 0.5, 0.3, 1])
    })

    it("shifts the values back to [0, 1]", () => {
      const actTensor = tf.tensor4d([-1, 0, 1], [1, 1, 1, 3])
      const result = normalizeForLayer({ actTensor, layer, inputRange: [-1, 1] })
      expectClose(result.dataSync(), [0, 0.5, 1])
    })
  })
})

describe("getLayersToUpdate", () => {
  const layers = (["input", "hidden", "hidden", "output"] as const).map(
    (layerPos, index) => ({ lid: `layer${index}`, index, layerPos }) as NeuronLayer,
  )
  const getIdxs = (options: Parameters<typeof getLayersToUpdate>[1]) =>
    getLayersToUpdate(layers, options).map((l) => l.index)

  it("returns all layers for a new sample", () => {
    expect(getIdxs({})).toEqual([0, 1, 2, 3])
  })

  it("skips layers that already show the sample", () => {
    expect(getIdxs({ updated: new Set(["layer0", "layer2"]) })).toEqual([1, 3])
  })

  it("returns only the focussed layer", () => {
    expect(getIdxs({ focusIdx: 0 })).toEqual([0])
    expect(getIdxs({ focusIdx: 1, updated: new Set(["layer1"]) })).toEqual([])
  })

  it("adds the output layer for the next token prediction", () => {
    expect(getIdxs({ focusIdx: 1, isNextToken: true })).toEqual([1, 3])
    const updated = new Set(["layer3"])
    expect(getIdxs({ focusIdx: 1, isNextToken: true, updated })).toEqual([1])
  })
})

describe("getActivations", () => {
  function createDenseModel() {
    const input = tf.input({ shape: [3] })
    const hidden = apply(tf.layers.dense({ units: 4, activation: "tanh" }), input)
    const output = apply(tf.layers.dense({ units: 2, activation: "softmax" }), hidden)
    return tf.model({ inputs: input, outputs: output })
  }
  const model = createDenseModel()
  const source = createSource(model)
  const createDenseSample = () => createSample([1, -2, 0.5], [1, 3])

  it("writes the normalized values of all layers into their slots", async () => {
    const layers = createLayers(model)
    const sample = createDenseSample()
    const result = await getActivations(cpuBackend, model, layers, sample, { source })
    const [input, hidden, output] = predictAll(model, sample.xTensor)
    const expected = [normalize(input), normalize(hidden), output].map((t) => t.dataSync())
    for (const [i, layer] of layers.entries()) {
      expectClose(getLayerValues(layer), expected[i])
      expectClose(result?.[i].normalizedActivations, expected[i])
    }
  })

  it("returns the raw activations only for the output layer", async () => {
    const sample = createDenseSample()
    const layers = createLayers(model)
    const result = await getActivations(cpuBackend, model, layers, sample, { source })
    expect(result?.[0].activations).toBeUndefined()
    expect(result?.[1].activations).toBeUndefined()
    expectClose(result?.[2].activations, predictAll(model, sample.xTensor)[2].dataSync())
  })

  it("leaves the other layers of the page untouched", async () => {
    const layers = createLayers(model)
    layers[0].page.getValues().fill(7)
    const result = await getActivations(cpuBackend, model, [layers[1]], createDenseSample(), {
      source,
    })
    expect(Object.keys(result!)).toEqual(["1"])
    expect([...getLayerValues(layers[0])]).toEqual([7, 7, 7])
    expect([...getLayerValues(layers[1])]).not.toContain(7)
    expect([...getLayerValues(layers[2])]).toEqual([7, 7])
  })

  it("marks only the range of the layer for the upload", async () => {
    const layers = createLayers(model)
    const { attribute } = layers[1].page
    const { version } = attribute
    await getActivations(cpuBackend, model, [layers[1]], createDenseSample(), { source })
    expect(attribute.updateRanges).toEqual([{ start: 3, count: 4 }])
    expect(attribute.version).toBeGreaterThan(version)
  })

  it("returns nothing if aborted", async () => {
    // each call is 100ms later: the forward pass yields before the next layer and checks for an abort
    let now = 0
    vi.spyOn(performance, "now").mockImplementation(() => (now += 100))
    const layers = createLayers(model)
    const sample = createDenseSample()
    const { numTensors } = tf.memory()
    const shouldAbort = vi.fn(() => true)
    const result = await getActivations(cpuBackend, model, layers, sample, { source, shouldAbort })
    expect(shouldAbort).toHaveBeenCalled()
    expect(result).toBeUndefined()
    expect(tf.memory().numTensors).toBe(numTensors)
  })

  it("disposes all tensors except for the sample", async () => {
    const layers = createLayers(model)
    const sample = createDenseSample()
    const { numTensors } = tf.memory()
    await getActivations(cpuBackend, model, layers, sample, { source })
    expect(tf.memory().numTensors).toBe(numTensors)
    expect(sample.xTensor.isDisposed).toBe(false)
  })
})

describe("getActivations for token models", () => {
  const [vocabSize, seqLen, dim] = [7, 6, 4]
  const tokenizer = {
    encodeDict: { "<PAD>": 0, "<START>": 1, "<OOV>": 2 },
  } as unknown as TokenizerType
  const tokens = [1, 4, 3, 5, 0, 0]
  const seqPos = 3 // the last token before the padding
  const createTokenSample = () => createSample(tokens, [1, seqLen], "int32")

  function createDecoder() {
    const input = tf.input({ shape: [seqLen], dtype: "int32" })
    const x = apply(tf.layers.embedding({ inputDim: vocabSize, outputDim: dim }), input)
    const attention = MultiHeadAttention.constructorFunc({ numHeads: 2, keyDim: 2 })
    const attended = attention.apply([x, x], { useCausalMask: true }) as tf.SymbolicTensor
    const output = apply(tf.layers.dense({ units: vocabSize, activation: "softmax" }), attended)
    return tf.model({ inputs: input, outputs: output })
  }
  const model = createDecoder()
  const outputIdx = model.layers.length - 1
  const source = createSource(model) // full forward passes
  const options = { source, seqPos, tokenInput: { tokenizer, task: "nextToken" as const } }
  it("shows only the prediction at the current position", async () => {
    const layers = createLayers(model, true)
    const sample = createTokenSample()
    const result = await getActivations(cpuBackend, model, layers, sample, options)
    const output = predictAll(model, sample.xTensor)[outputIdx]
    const expected = output.slice([0, seqPos, 0], [1, 1, -1]).dataSync()
    expectClose(result?.[outputIdx].activations, expected)
    expectClose(getLayerValues(layers[outputIdx]), expected)
  })

  it("scales the hidden layers by the text", async () => {
    const layers = createLayers(model, true)
    const sample = createTokenSample()
    await getActivations(cpuBackend, model, layers, sample, options)
    const expected = normalizeSequence(predictAll(model, sample.xTensor)[1], seqPos + 1)
    expectClose(getLayerValues(layers[1]), expected.dataSync())
  })

  it("gives the same result for the text if computed incrementally", async () => {
    const [fullLayers, layers] = [createLayers(model, true), createLayers(model, true)]
    const incremental = createSource(model, true)
    const start: Sample = createSample([1, 4, 0, 0, 0, 0], [1, seqLen], "int32")
    const sample = createTokenSample()
    const full = await getActivations(cpuBackend, model, fullLayers, sample, options)
    await getActivations(cpuBackend, model, layers, start, {
      ...options,
      source: incremental,
      seqPos: 1,
    })
    const result = await getActivations(cpuBackend, model, layers, sample, {
      ...options,
      source: incremental,
    })
    expectClose(result?.[outputIdx].activations, full![outputIdx].activations!)
    for (const i of [1, 2]) {
      const numText = (seqPos + 1) * dim // the padding isn't computed, see IncrementalActivations
      const [actual, expected] = [layers[i], fullLayers[i]].map(getLayerValues)
      expectClose(actual.subarray(0, numText), expected.subarray(0, numText))
      expect(actual.subarray(numText).every((v) => v === 0)).toBe(true)
    }
    incremental.dispose()
  })

  it("keeps no tensors per incremental update", async () => {
    const layers = createLayers(model, true)
    const incremental = createSource(model, true)
    const sample = createTokenSample()
    const update = () =>
      getActivations(cpuBackend, model, layers, sample, { ...options, source: incremental })
    await update()
    const { numTensors } = tf.memory()
    incremental.reset()
    await update()
    expect(tf.memory().numTensors).toBe(numTensors)
    incremental.dispose()
  })

  it("keeps the input neutral for the next token prediction", async () => {
    const layers = createLayers(model, true)
    layers[0].page.getValues().fill(7)
    await getActivations(cpuBackend, model, layers, createTokenSample(), options)
    expect([...getLayerValues(layers[0])]).toEqual(Array(seqLen).fill(0))
  })

  it("colors the input by the impact on a classification", async () => {
    const input = tf.input({ shape: [seqLen] })
    const embedded = apply(tf.layers.embedding({ inputDim: vocabSize, outputDim: 2 }), input)
    const pooled = apply(tf.layers.globalAveragePooling1d(), embedded)
    const output = apply(tf.layers.dense({ units: 2, activation: "softmax" }), pooled)
    const classifier = tf.model({ inputs: input, outputs: output })
    const layers = createLayers(classifier)
    const sample = createTokenSample()
    await getActivations(cpuBackend, classifier, layers, sample, {
      source: createSource(classifier),
      tokenInput: { tokenizer, task: "classification" },
    })
    const expected = getTokenAttribution(classifier, sample.xTensor, tokens, tokenizer).dataSync()
    expect(Math.max(...expected.map(Math.abs))).toBeCloseTo(1)
    expectClose(getLayerValues(layers[0]), expected)
  })

  it("falls back to full forward passes if the layers mix positions", async () => {
    const input = tf.input({ shape: [seqLen], dtype: "int32" })
    const embedded = apply(tf.layers.embedding({ inputDim: vocabSize, outputDim: dim }), input)
    const mixed = apply(tf.layers.lstm({ units: 3, returnSequences: true }), embedded)
    const output = apply(tf.layers.dense({ units: vocabSize, activation: "softmax" }), mixed)
    const lstm = tf.model({ inputs: input, outputs: output })
    const layers = createLayers(lstm, true)
    const sample = createTokenSample()
    const result = await getActivations(cpuBackend, lstm, layers, sample, {
      ...options,
      source: createSource(lstm, true),
    })
    const expected = predictAll(lstm, sample.xTensor)[3].slice([0, seqPos, 0], [1, 1, -1])
    expectClose(result?.[3].activations, expected.dataSync())
  })
})
