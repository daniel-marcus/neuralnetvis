import { describe, it, expect } from "vitest"
import * as tf from "@tensorflow/tfjs"
import type { CachedKeysValues } from "./multi-head-attention"
import { MAX_RECENT, RotaryGroupQueryAttention } from "./rotary-group-query-attention"

const [seqLen, dim, headDim, numQueryHeads, numKeyValueHeads] = [6, 8, 4, 4, 2]
const [ropeMaxWavelength, epsilon] = [100, 1e-5]

const maxDiff = (a: tf.Tensor, b: tf.Tensor) => a.sub(b).abs().max().dataSync()[0]

type AttentionLayer = tf.layers.Layer & {
  isCausal: boolean
  attendWithCache: (
    x: tf.Tensor,
    cached?: CachedKeysValues,
  ) => CachedKeysValues & { output: tf.Tensor }
}

const lfm3 = { useHeadGate: true, ropePartialFactor: 0.5, slidingWindow: 3 }
type Options = Partial<typeof lfm3>

function createAttention(qkNorm = true, options: Options = {}) {
  const inp = tf.input({ shape: [seqLen, dim] })
  const layer = RotaryGroupQueryAttention.constructorFunc({
    headDim,
    numQueryHeads,
    numKeyValueHeads,
    ropeMaxWavelength,
    qkNormEpsilon: qkNorm ? epsilon : null,
    ...options,
  }) as AttentionLayer
  const out = layer.apply([inp, inp], { useCausalMask: true }) as tf.SymbolicTensor // as in Keras: attn(x, x)
  layer.setWeights(layer.getWeights().map((w) => tf.randomNormal(w.shape))) // incl. random qk-norm scales
  return { model: tf.model({ inputs: inp, outputs: out }), layer }
}

const rmsNorm = (t: tf.Tensor, scale: tf.Tensor) =>
  t.div(t.square().mean(-1, true).add(epsilon).sqrt()).mul(scale)

// straightforward implementation: each query head i uses key/value head floor(i / groupSize) (repeated),
// RoPE: features (j, j + headDim / 2) rotated by position / maxWavelength^(2j / headDim)
function reference(
  layer: tf.layers.Layer,
  x: tf.Tensor,
  qkNorm = true,
  { useHeadGate, ropePartialFactor = 1, slidingWindow = Infinity }: Options = {},
) {
  const norm = (t: tf.Tensor, scale: tf.Tensor) => (qkNorm ? rmsNorm(t, scale) : t)
  return tf.tidy(() => {
    const [wq, wk, wv, wo, normQ, normK, wGate] = layer.getWeights()
    const [batch, steps] = x.shape
    const project = (w: tf.Tensor, heads: number) =>
      tf.einsum("btd,dnh->bnth", x, w.reshape([dim, heads, headDim])) // [B, heads, T, H]
    const half = headDim / 2
    const isRotated = tf
      .range(0, half)
      .less(ropePartialFactor * half)
      .toFloat()
    const invFreq = tf.pow(ropeMaxWavelength, tf.range(0, half).mul(-2 / headDim)).mul(isRotated)
    const angles = tf.range(0, steps).expandDims(1).mul(invFreq.expandDims(0)) // [T, half]
    const [cos, sin] = [tf.cos(angles), tf.sin(angles)]
    const rope = (t: tf.Tensor) => {
      const [a, b] = tf.split(t, 2, -1) // [B, N, T, half]
      return tf.concat([a.mul(cos).sub(b.mul(sin)), b.mul(cos).add(a.mul(sin))], -1)
    }
    const groupSize = numQueryHeads / numKeyValueHeads
    const repeat = (t: tf.Tensor) =>
      tf.gather(
        t,
        Array.from({ length: numQueryHeads }, (_, i) => Math.floor(i / groupSize)),
        1,
      )
    const q = rope(norm(project(wq, numQueryHeads), normQ))
    const k = repeat(rope(norm(project(wk, numKeyValueHeads), normK)))
    const v = repeat(project(wv, numKeyValueHeads))
    const hidden = Array.from({ length: steps }, (_, i) =>
      Array.from({ length: steps }, (_col, j) => (j > i || j <= i - slidingWindow ? 1 : 0)),
    )
    const scores = tf
      .matMul(q, k, false, true)
      .div(Math.sqrt(headDim))
      .add(tf.tensor2d(hidden).mul(-1e9))
    let attended = tf.matMul(tf.softmax(scores), v) // [B, N, T, H]
    if (useHeadGate) {
      attended = attended.mul(tf.einsum("btd,dn->bnt", x, wGate).sigmoid().expandDims(-1))
    }
    return tf
      .einsum("bnth,nhd->btd", attended, wo.reshape([numQueryHeads, headDim, dim]))
      .reshape([batch, steps, dim])
  })
}

describe("RotaryGroupQueryAttention", () => {
  const x = tf.randomNormal([2, seqLen, dim])

  it("should match the reference implementation (causal, with and without qk-norm)", () => {
    for (const qkNorm of [true, false]) {
      const { model, layer } = createAttention(qkNorm)
      expect(layer.isCausal).toBe(true)
      expect(layer.getWeights()).toHaveLength(qkNorm ? 6 : 4)
      const y = model.predict(x) as tf.Tensor
      expect(y.shape).toEqual([2, seqLen, dim])
      expect(maxDiff(y, reference(layer, x, qkNorm))).toBeLessThan(1e-4)
    }
  })

  it("should use a single graph input for [x, x]", () => {
    const { layer } = createAttention()
    expect(layer.inboundNodes[0].inboundLayers).toHaveLength(1)
  })

  it("should give the same outputs with a KV cache (new positions with an offset)", () => {
    const { model, layer } = createAttention()
    const full = model.predict(x) as tf.Tensor
    let cached: CachedKeysValues | undefined
    const outputs: tf.Tensor[] = []
    for (const [start, size] of [
      [0, 3],
      [3, 1],
      [4, 2],
    ]) {
      const { output, key, value } = layer.attendWithCache(x.slice([0, start], [-1, size]), cached)
      outputs.push(output)
      cached = { key, value }
      expect(key.shape).toEqual([2, numKeyValueHeads, start + size, headDim])
    }
    expect(maxDiff(tf.concat(outputs, 1), full)).toBeLessThan(1e-4)
  })

  it.each<[string, Options]>([
    ["a gate per head", { useHeadGate: true }],
    ["partial RoPE", { ropePartialFactor: 0.5 }],
    ["a sliding window", { slidingWindow: 3 }],
    ["all of them", lfm3],
  ])("should match the reference implementation with %s", (_name, options) => {
    const { model, layer } = createAttention(true, options)
    expect(layer.getWeights()).toHaveLength(options.useHeadGate ? 7 : 6)
    const y = model.predict(x) as tf.Tensor
    const expected = reference(layer, x, true, options)
    expect(maxDiff(y, expected)).toBeLessThan(1e-4)
    // the option makes a difference
    expect(maxDiff(expected, reference(layer, x))).toBeGreaterThan(1e-2)
  })

  it("should only cache the keys and values in the sliding window", () => {
    const { layer, model } = createAttention(true, lfm3)
    const full = model.predict(x) as tf.Tensor
    for (const sizes of [
      [1, 1, 1, 1, 1, 1],
      [5, 1],
      [2, 4],
      [1, 2, 3],
    ]) {
      let cached: CachedKeysValues | undefined
      const outputs: tf.Tensor[] = []
      let start = 0
      for (const size of sizes) {
        const result = layer.attendWithCache(x.slice([0, start], [-1, size]), cached)
        start += size
        outputs.push(result.output)
        cached = result
        expect(result.key.shape[2]).toBe(Math.min(start, lfm3.slidingWindow - 1))
        expect(result.numPositions).toBe(start)
      }
      expect(maxDiff(tf.concat(outputs, 1), full), `sizes ${sizes}`).toBeLessThan(1e-4)
    }
  })

  it("should split the cache of long texts, with the same outputs", () => {
    const { layer } = createAttention(true, { useHeadGate: true })
    const sizes = [MAX_RECENT - 1, 1, 1, 1, 7, 1, ...Array(MAX_RECENT).fill(1), 1]
    const n = MAX_RECENT
    // number of settled positions: only for single tokens, moved there when MAX_RECENT are reached
    const numSettled = new Map([
      [0, 0],
      [1, 0],
      [2, n],
      [3, n],
      [4, 0],
      [5, n + 9],
      [6, n + 9],
    ])
    numSettled.set(sizes.length - 2, 2 * n + 9).set(sizes.length - 1, 2 * n + 9)
    const long = tf.randomNormal([1, sizes.reduce((a, b) => a + b), dim])
    const full = layer.attendWithCache(long).output // without a cache
    let cached: CachedKeysValues | undefined
    const outputs: tf.Tensor[] = []
    let start = 0
    for (const [i, size] of sizes.entries()) {
      const result = layer.attendWithCache(long.slice([0, start], [-1, size]), cached)
      start += size
      outputs.push(result.output)
      cached = result
      const settled = result.settled?.key.shape[2] ?? 0
      if (numSettled.has(i)) expect(settled, `step ${i}`).toBe(numSettled.get(i))
      expect(settled + result.key.shape[2]!).toBe(start)
      expect(result.numPositions).toBe(start)
    }
    expect(maxDiff(tf.concat(outputs, 1), full)).toBeLessThan(1e-4)
  })

  it("should keep the options in the config", () => {
    const { layer } = createAttention(true, lfm3)
    expect(layer.getConfig()).toMatchObject(lfm3)
  })

  it("should only support self-attention", () => {
    const { layer } = createAttention()
    const other = tf.input({ shape: [seqLen, dim] })
    expect(() => layer.apply([tf.input({ shape: [seqLen, dim] }), other])).toThrow(
      "only self-attention",
    )
  })
})
