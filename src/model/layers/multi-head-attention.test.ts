import { describe, it, expect, vi } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { getAttentionInputRange, MultiHeadAttention } from "./multi-head-attention"

const seqLen = 6
const dim = 8
const numHeads = 2
const keyDim = 4

const maxDiff = (a: tf.Tensor, b: tf.Tensor) => a.sub(b).abs().max().dataSync()[0]

const create = (args: object) => MultiHeadAttention.constructorFunc({ numHeads, keyDim, ...args })

type AttentionLayer = tf.layers.Layer & {
  getAttentionScores: (x: tf.Tensor) => tf.Tensor
}

function createSelfAttentionModel() {
  const inp = tf.input({ shape: [seqLen, dim] })
  const x = tf.layers.dense({ units: dim }).apply(inp) as tf.SymbolicTensor
  const mha = MultiHeadAttention.constructorFunc({ numHeads, keyDim }) as AttentionLayer
  const attn = mha.apply([x, x]) as tf.SymbolicTensor // as in Keras: mha(x, x)
  const res = tf.layers.add().apply([x, attn]) as tf.SymbolicTensor // x is used again after the attention layer
  const pooled = tf.layers.globalAveragePooling1d().apply(res) as tf.SymbolicTensor
  const out = tf.layers
    .dense({ units: 2, activation: "softmax" })
    .apply(pooled) as tf.SymbolicTensor
  return { model: tf.model({ inputs: inp, outputs: out }), mha, mhaInput: x }
}

// a single attention layer on the model input
function createAttention(
  args: { useCausalMask?: boolean; valueDim?: number; useBias?: boolean } = {},
) {
  const { useCausalMask = false, ...layerArgs } = args
  const inp = tf.input({ shape: [seqLen, dim] })
  const mha = MultiHeadAttention.constructorFunc({
    numHeads,
    keyDim,
    ...layerArgs,
  }) as AttentionLayer
  const out = mha.apply([inp, inp], { useCausalMask }) as tf.SymbolicTensor
  mha.setWeights(mha.getWeights().map((w) => tf.randomNormal(w.shape))) // incl. non-zero biases
  return { model: tf.model({ inputs: inp, outputs: out }), mha }
}

async function getArtifacts(model: tf.LayersModel) {
  let artifacts: tf.io.ModelArtifacts | undefined
  await model.save(
    tf.io.withSaveHandler(async (a) => {
      artifacts = a
      return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" } }
    }),
  )
  return artifacts!
}

type KerasLayerJson = {
  class_name: string
  config: Record<string, unknown>
  inbound_nodes: unknown[][]
}

const project = (x: tf.Tensor, kernel: tf.Tensor, bias: tf.Tensor) =>
  tf.einsum("abc,cde->abde", x, kernel).add(bias)

// Keras' MultiHeadAttention with the einsum equations of its EinsumDense sublayers and _compute_attention
// (B: batch, T/S: query/key positions, D: features, N: heads, H: head dim) and the layer's weights
function reference(mha: tf.layers.Layer, x: tf.Tensor, causal: boolean) {
  return tf.tidy(() => {
    const [qk, qb, kk, kb, vk, vb, ok, ob] = mha.getWeights()
    const [q, k, v] = [project(x, qk, qb), project(x, kk, kb), project(x, vk, vb)] // [B, T, N, H]
    let scores = tf.einsum("aecd,abcd->acbe", k, q.mul(1 / Math.sqrt(keyDim))) // [B, N, T, S]
    if (causal) {
      const future = tf.sub(1, tf.linalg.bandPart(tf.ones([seqLen, seqLen]), -1, 0))
      scores = scores.add(future.mul(-1e9))
    }
    const weights = tf.softmax(scores)
    const attended = tf.einsum("acbe,aecd->abcd", weights, v) // [B, T, N, H]
    return { output: tf.einsum("abcd,cde->abe", attended, ok).add(ob), scores: weights }
  })
}

describe("MultiHeadAttention (self-attention)", () => {
  const xs = tf.randomNormal([3, seqLen, dim])
  const ys = tf.oneHot(tf.tensor1d([0, 1, 0], "int32"), 2)

  it("uses a single graph input for [x, x]", () => {
    const { mha } = createSelfAttentionModel()
    expect(mha.inboundNodes[0].inboundLayers).toHaveLength(1)
  })

  it("has the weights of Keras' EinsumDense sublayers", () => {
    const { mha } = createAttention({ valueDim: 3 })
    const weights = mha.weights.map((w) => [w.originalName.slice(mha.name.length + 1), w.shape])
    expect(weights).toEqual([
      ["query_dense/kernel", [dim, numHeads, keyDim]],
      ["query_dense/bias", [numHeads, keyDim]],
      ["key_dense/kernel", [dim, numHeads, keyDim]],
      ["key_dense/bias", [numHeads, keyDim]],
      ["value_dense/kernel", [dim, numHeads, 3]],
      ["value_dense/bias", [numHeads, 3]],
      ["output_dense/kernel", [numHeads, 3, dim]],
      ["output_dense/bias", [dim]],
    ])
    expect(createAttention({ useBias: false }).mha.weights).toHaveLength(4)
  })

  it.each([
    ["without causal mask", false],
    ["with causal mask", true],
  ])("computes the same as Keras' einsum implementation %s", (_, causal) => {
    const { model, mha } = createAttention({ useCausalMask: causal })
    const x = tf.randomNormal([2, seqLen, dim])
    const expected = reference(mha, x, causal)
    expect(maxDiff(model.predict(x) as tf.Tensor, expected.output)).toBeLessThan(1e-5)
    expect(maxDiff(mha.getAttentionScores(x), expected.scores)).toBeLessThan(1e-6)
  })

  it("works with predict and evaluate", () => {
    const { model } = createSelfAttentionModel()
    model.compile({ optimizer: "sgd", loss: "categoricalCrossentropy" })
    const pred = model.predict(xs) as tf.Tensor
    expect(pred.shape).toEqual([3, 2])
    const loss = model.evaluate(xs, ys) as tf.Scalar
    expect(Number.isFinite(loss.dataSync()[0])).toBe(true)
  })

  it("is trainable", async () => {
    const { model, mha } = createSelfAttentionModel()
    model.compile({ optimizer: "adam", loss: "categoricalCrossentropy" })
    const before = mha.getWeights().map((w) => w.clone()) // getWeights: the variables
    const history = await model.fit(xs, ys, { epochs: 2, verbose: 0 })
    expect(history.history.loss.every((l) => Number.isFinite(l as number))).toBe(true)
    const after = mha.getWeights()
    before.forEach((w, i) => expect(maxDiff(w, after[i]), mha.weights[i].name).toBeGreaterThan(0))
  })

  it("applies dropout to the attention weights in training only", () => {
    const inp = tf.input({ shape: [seqLen, dim] })
    const mha = MultiHeadAttention.constructorFunc({ numHeads, keyDim, dropout: 0.5 })
    mha.apply([inp, inp])
    const x = tf.randomNormal([1, seqLen, dim])
    const inference = mha.apply(x) as tf.Tensor
    expect(maxDiff(mha.apply(x, { training: false }) as tf.Tensor, inference)).toBe(0)
    expect(maxDiff(mha.apply(x, { training: true }) as tf.Tensor, inference)).toBeGreaterThan(1e-3)
  })

  it("loads models exported from Keras with [x, x] inputs", async () => {
    const { model } = createSelfAttentionModel()
    const artifacts = await getArtifacts(model)
    const topology = artifacts.modelTopology as { config: { layers: KerasLayerJson[] } }
    const mhaJson = topology.config.layers.find((l) => l.class_name === "MultiHeadAttention")!
    const [x] = mhaJson.inbound_nodes[0]
    mhaJson.inbound_nodes = [[x, x]]

    const warn = vi.spyOn(console, "warn")
    const loaded = await tf.loadLayersModel(tf.io.fromMemory(artifacts))
    expect(warn).not.toHaveBeenCalledWith(expect.stringContaining("non-serializable"))
    warn.mockRestore()

    const expected = (model.predict(xs) as tf.Tensor).arraySync()
    expect((loaded.predict(xs) as tf.Tensor).arraySync()).toEqual(expected)
  })

  it("saves the config of Keras' MultiHeadAttention", async () => {
    const artifacts = await getArtifacts(createSelfAttentionModel().model)
    const topology = artifacts.modelTopology as { config: { layers: KerasLayerJson[] } }
    const { config } = topology.config.layers.find((l) => l.class_name === "MultiHeadAttention")!
    expect(config).toMatchObject({
      num_heads: numHeads,
      key_dim: keyDim,
      value_dim: keyDim,
      dropout: 0,
      use_bias: true,
      output_shape: null,
      attention_axes: [1],
      kernel_initializer: { class_name: "VarianceScaling" }, // glorotUniform
      bias_initializer: { class_name: "Zeros" },
      kernel_regularizer: null,
      query_shape: [null, seqLen, dim],
      key_shape: [null, seqLen, dim],
      value_shape: [null, seqLen, dim],
    })
  })

  it("applies the causal mask from the call kwargs of models exported from Keras", async () => {
    // Keras: mha(x, x, use_causal_mask=True), see parseModelObject in import-keras.ts
    const inp = tf.input({ shape: [seqLen, dim] })
    const mha = MultiHeadAttention.constructorFunc({ numHeads, keyDim }) as AttentionLayer
    const model = tf.model({ inputs: inp, outputs: mha.apply([inp, inp]) as tf.SymbolicTensor })
    const artifacts = await getArtifacts(model)
    const topology = artifacts.modelTopology as { config: { layers: KerasLayerJson[] } }
    const mhaJson = topology.config.layers.find((l) => l.class_name === "MultiHeadAttention")!
    const [x] = mhaJson.inbound_nodes[0] as [string, number, number, object]
    const xWithKwargs = [x[0], x[1], x[2], { use_causal_mask: true }] // tfjs: snake_case in model.json
    mhaJson.inbound_nodes = [[xWithKwargs, xWithKwargs]]
    const loaded = await tf.loadLayersModel(tf.io.fromMemory(artifacts))

    // changing the last position must not change the outputs of the earlier positions
    const xs1 = tf.randomNormal([1, seqLen, dim])
    const xs2 = tf.concat([xs1.slice([0, 0, 0], [1, seqLen - 1, dim]), tf.ones([1, 1, dim])], 1)
    const [out1, out2] = [xs1, xs2].map((batch) => loaded.predict(batch) as tf.Tensor)
    const earlier = (t: tf.Tensor) => t.slice([0, 0, 0], [1, seqLen - 1, dim])
    expect(maxDiff(earlier(out1), earlier(out2))).toBeLessThan(1e-6)
    expect(maxDiff(out1, out2)).toBeGreaterThan(1e-3)

    // attention scores above the diagonal (attending to future positions) are zero
    const loadedMha = loaded.layers.find((l) => l.getClassName() === mha.getClassName())
    const scores = (loadedMha as AttentionLayer).getAttentionScores(xs1)
    const future = tf.sub(1, tf.linalg.bandPart(tf.ones([seqLen, seqLen]), -1, 0))
    expect(scores.mul(future).abs().max().dataSync()[0]).toBe(0)

    // and saving the model keeps it
    const resaved = (await getArtifacts(loaded)).modelTopology as typeof topology
    const resavedMha = resaved.config.layers.find((l) => l.class_name === "MultiHeadAttention")!
    expect(resavedMha.inbound_nodes[0][0]).toEqual(xWithKwargs)
  })

  it("throws for cross-attention and unsupported options", () => {
    const [query, value] = [0, 1].map(() => tf.input({ shape: [seqLen, dim] }))
    expect(() => create({}).apply([query, value])).toThrow("only self-attention")
    expect(() => create({ outputShape: 4 })).toThrow("output_shape")
    expect(() => create({ attentionAxes: [1, 2] })).toThrow("attention_axes")
    expect(() => create({ kernelRegularizer: "l2" })).toThrow("regularizer")
    expect(() => create({ biasConstraint: "nonNeg" })).toThrow("constraint")
    expect(() => create({ attentionAxes: [1], outputShape: null })).not.toThrow()
  })
})

const cache = (layer: tf.layers.Layer) =>
  (layer as unknown as { causalMasks: Map<number, tf.Tensor> }).causalMasks

describe("MultiHeadAttention causal mask cache", () => {
  const { model, mha } = createAttention({ useCausalMask: true })
  const xs = tf.randomNormal([2, seqLen, dim])

  it("computes the mask only once", () => {
    tf.tidy(() => model.predict(xs))
    const [cached] = [...cache(mha).values()]
    tf.tidy(() => model.predict(xs))
    tf.tidy(() => model.predict(xs.slice([0, 0, 0], [1, -1, -1]))) // other batch size: same mask
    expect(cache(mha).size).toBe(1)
    expect([...cache(mha).values()][0]).toBe(cached)
  })

  it("keeps the masks of the last sequence lengths only", () => {
    // e.g. LoRA training: batches trimmed to their longest sample
    const inp = tf.input({ shape: [seqLen, dim] })
    const layer = MultiHeadAttention.constructorFunc({ numHeads, keyDim })
    layer.apply([inp, inp], { useCausalMask: true })
    const run = (length: number) =>
      tf.tidy(() => layer.apply(tf.randomNormal([1, length, dim])) as tf.Tensor).dispose()
    run(seqLen)
    const numTensors = tf.memory().numTensors
    for (let length = 2; length <= seqLen; length++) run(length) // length 1: no mask
    expect([...cache(layer).keys()]).toEqual([3, 4, 5, 6]) // seqLen 6
    expect(tf.memory().numTensors).toBe(numTensors + 3) // 3 more masks
    layer.dispose()
    expect(cache(layer).size).toBe(0)
  })
})

describe("getAttentionInputRange", () => {
  const [seqLength, size] = [6, 4]
  const shape = [null, seqLength, size]
  const makeLayer = (isCausal: boolean) =>
    ({ outputShape: shape, isCausal }) as unknown as tf.layers.Layer
  const prevLayer = { outputShape: shape } as unknown as tf.layers.Layer
  const nIdx = 2 * size + 1 // position 2

  it("covers the positions up to the neuron's own with a causal mask", () => {
    expect(getAttentionInputRange(makeLayer(true), nIdx, prevLayer)).toEqual({
      start: 0,
      length: 3 * size,
    })
    // cross-attention on a shorter sequence
    const shortLayer = { outputShape: [null, 2, size] } as unknown as tf.layers.Layer
    expect(getAttentionInputRange(makeLayer(true), nIdx, shortLayer).length).toBe(2 * size)
  })

  it("covers the whole previous layer without a causal mask", () => {
    expect(getAttentionInputRange(makeLayer(false), nIdx, prevLayer)).toEqual({
      start: 0,
      length: seqLength * size,
    })
  })
})
