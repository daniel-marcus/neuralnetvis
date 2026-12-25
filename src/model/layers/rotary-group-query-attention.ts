import * as tf from "@tensorflow/tfjs"
import type { LayerArgs } from "@tensorflow/tfjs-layers/dist/engine/topology"
import type { Initializer } from "@tensorflow/tfjs-layers/dist/initializers"
import type { Kwargs } from "@tensorflow/tfjs-layers/dist/types"
import { causalAdder, getAttentionInputRange, type CachedKeysValues } from "./multi-head-attention"
import { getInitializer } from "./registry"
import { canFuseRope, fusedRope, sliceTable } from "./fused"
import { rmsNormalize } from "./rms-normalization"
import type { LayerDef } from "./types"

// Self-attention with rotary position embeddings (RoPE) and fewer key/value heads than query heads (grouped
// query attention), optionally with qk-norm (RMSNorm over each head of the queries and keys, before RoPE),
// as in Llama, Qwen or LFM2 models. Same as RotaryGroupQueryAttention in ml-notebooks/lfm2.py (Keras'
// GroupQueryAttention + RoPE of keras_hub's RotaryEmbedding + qk-norm).
// Only here, for LFM3 (modeling_lfm3.py in https://huggingface.co/LiquidAI/LFM3-1.7B): a gate per head, partial RoPE
// and a sliding window.
// references: https://github.com/keras-team/keras/blob/v3.15.1/keras/src/layers/attention/grouped_query_attention.py,
// https://github.com/keras-team/keras-hub/blob/v0.25.0/keras_hub/src/layers/modeling/rotary_embedding.py

export const RotaryGroupQueryAttention: LayerDef<"RotaryGroupQueryAttention"> = {
  constructorFunc: (args) => new RotaryGroupQueryAttentionLayer(args),
  isUserAddable: false,
  getInputRange: getAttentionInputRange,
  hasRegionInputsOnly: true,
}

export interface RotaryGroupQueryAttentionArgs extends LayerArgs {
  headDim: number
  numQueryHeads: number
  numKeyValueHeads: number
  useBias?: boolean // only false
  useGate?: boolean // only false (Keras: a gate per feature)
  useHeadGate?: boolean // output of each head * sigmoid(gate), one gate per head and position
  slidingWindow?: number | null // each position only sees the last n positions, including itself
  dropout?: number // ignored (inference)
  ropeMaxWavelength?: number
  ropePartialFactor?: number // only this part of the features is rotated (the first frequencies), default: 1
  qkNormEpsilon?: number | null // null: no qk-norm
  kernelInitializer?: string | tf.serialization.ConfigDict
}

// KV cache of long texts: tensors can't grow, each new token copies the keys and values it is appended to. Only the
// last ones (up to this number), then they are moved to the settled ones, which are copied only for that
export const MAX_RECENT = 512

type Input = tf.Tensor | tf.SymbolicTensor
const toList = <T>(x: T | T[]) => (Array.isArray(x) ? x : [x])
const toHeadsFirst = (t: tf.Tensor) => t.transpose([0, 2, 1, 3]) // [B, T, N, H] <-> [B, N, T, H]

class RotaryGroupQueryAttentionLayer extends tf.layers.Layer {
  static className = "RotaryGroupQueryAttention"
  private headDim: number
  private numQueryHeads: number
  private numKeyValueHeads: number
  private ropeMaxWavelength: number
  private ropePartialFactor: number
  private useHeadGate: boolean
  private slidingWindow: number | null
  private qkNormEpsilon: number | null
  private kernelInitializer: Initializer
  // Keras: mha(x, x, use_causal_mask=True), kept on the layer as in Keras3MultiHeadAttentionLayer
  private useCausalMask = false
  private kernels!: Record<"query" | "key" | "value" | "output", tf.LayerVariable>
  private norms?: Record<"query" | "key", tf.LayerVariable>
  private gate?: tf.LayerVariable
  private rope?: { cos: tf.Tensor2D; sin: tf.Tensor2D } // [positions, headDim], see getRope
  private seqLen = 0 // of the model input, if fixed: the size of the RoPE table

  get isCausal() {
    return this.useCausalMask
  }

  constructor(args: RotaryGroupQueryAttentionArgs) {
    super(args)
    if (args.useBias || args.useGate) {
      throw new Error("RotaryGroupQueryAttention: use_bias and use_gate are not supported")
    }
    if (args.numQueryHeads % args.numKeyValueHeads !== 0) {
      throw new Error(
        "RotaryGroupQueryAttention: num_query_heads must be divisible by num_key_value_heads",
      )
    }
    this.headDim = args.headDim
    this.numQueryHeads = args.numQueryHeads
    this.numKeyValueHeads = args.numKeyValueHeads
    this.ropeMaxWavelength = args.ropeMaxWavelength ?? 10000
    this.ropePartialFactor = args.ropePartialFactor ?? 1
    this.useHeadGate = args.useHeadGate ?? false
    this.slidingWindow = args.slidingWindow ?? null
    this.qkNormEpsilon = args.qkNormEpsilon ?? null
    this.kernelInitializer = getInitializer(args.kernelInitializer ?? "glorotUniform")
  }

  // weights as the sublayers in Keras (EinsumDense kernels "bqm,muh->bquh" etc., RMSNormalization scales),
  // in the order of import-keras.ts (without the gate: not in the Keras class)
  override build(inputShape: tf.Shape | tf.Shape[]): void {
    const shape = (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape
    const dim = shape[shape.length - 1] as number
    this.seqLen = (shape[1] as number | null) ?? 0
    const [h, nq, nkv] = [this.headDim, this.numQueryHeads, this.numKeyValueHeads]
    const kernel = (name: string, kernelShape: number[]) =>
      this.addWeight(`${name}/kernel`, kernelShape, "float32", this.kernelInitializer)
    this.kernels = {
      query: kernel("query", [dim, nq, h]),
      key: kernel("key", [dim, nkv, h]),
      value: kernel("value", [dim, nkv, h]),
      output: kernel("attention_output", [nq, h, dim]),
    }
    if (this.qkNormEpsilon !== null) {
      const scale = (name: string) =>
        this.addWeight(`${name}/scale`, [h], "float32", tf.initializers.ones())
      this.norms = { query: scale("query_norm"), key: scale("key_norm") }
    }
    if (this.useHeadGate) this.gate = kernel("gate", [dim, nq])
    this.built = true
  }

  // self-attention only: [x, x] (as in Keras) is a single graph input, see Keras3MultiHeadAttentionLayer.apply
  override apply(inputs: Input | Input[], kwargs: Kwargs = {}) {
    if (kwargs.useCausalMask) this.useCausalMask = true
    const [query, value, key] = toList(inputs)
    const isSelfAttention = (!value || value === query) && (!key || key === query)
    if (!isSelfAttention)
      throw new Error("RotaryGroupQueryAttention: only self-attention is supported")
    return super.apply(query, kwargs)
  }

  override computeOutputShape(inputShape: tf.Shape | tf.Shape[]) {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape
  }

  override call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => this.attend(toList(inputs)[0]).output)
  }

  /**
   * Self-attention of new positions x [B, T, D] to the cached positions and themselves (KV cache, see
   * IncrementalActivations). Returns the output [B, T, D] and the keys and values of all positions
   * [B, numKeyValueHeads, S, H] (after qk-norm and RoPE), with a sliding window only those that the next position
   * still sees. Without a window, those of long texts are split: settled and recent ones (key, value).
   */
  attendWithCache(x: tf.Tensor, cached?: CachedKeysValues) {
    const { output, key, value, numPositions, settled } = this.attend(x, cached)
    if (!this.slidingWindow) return { output, key, value, numPositions, settled }
    const numNeeded = this.slidingWindow - 1
    const numUnused = Math.max(key.shape[2]! - numNeeded, 0)
    const cut = (t: tf.Tensor) => (numUnused ? t.slice([0, 0, numUnused], [-1, -1, -1]) : t)
    return { output, key: cut(key), value: cut(value), numPositions }
  }

  private attend(x: tf.Tensor, cached?: CachedKeysValues) {
    const [batch, numQueries, dim] = x.shape as [number, number, number]
    const [h, nq, nkv] = [this.headDim, this.numQueryHeads, this.numKeyValueHeads]
    const { settled, recent } = this.splitCache(cached, numQueries)
    const numSettled = settled?.key.shape[2] ?? 0
    const numCached = numSettled + (recent?.key.shape[2] ?? 0)
    const offset = cached?.numPositions ?? numCached // position of the first query
    const flat = x.reshape([-1, dim])
    const project = (kernel: tf.LayerVariable, heads: number) =>
      flat.matMul(kernel.read().reshape([dim, heads * h])).reshape([batch, numQueries, heads, h])
    let [q, k] = [project(this.kernels.query, nq), project(this.kernels.key, nkv)]
    const v = project(this.kernels.value, nkv)
    if (this.norms) {
      const epsilon = this.qkNormEpsilon!
      q = rmsNormalize(q, this.norms.query.read(), epsilon)
      k = rmsNormalize(k, this.norms.key.read(), epsilon)
    }
    const { cos, sin } = this.getRope(offset + numQueries)
    ;[q, k] = [applyRope(q, cos, sin, offset), applyRope(k, cos, sin, offset)]

    const [newKey, newValue] = [toHeadsFirst(k), toHeadsFirst(v)] // [B, nkv, T, H]
    const key = recent ? tf.concat([recent.key, newKey], 2) : newKey // [B, nkv, S - numSettled, H]
    const value = recent ? tf.concat([recent.value, newValue], 2) : newValue
    // the query heads of a group share a key/value head (consecutive heads, as Keras' ops.repeat): the group's
    // queries in one matMul with its keys, no copies of the keys and values
    const groupSize = nq / nkv
    const groupedQ = toHeadsFirst(q.mul(1 / Math.sqrt(h))).reshape([
      batch,
      nkv,
      groupSize * numQueries,
      h,
    ])
    const numKeys = numCached + numQueries
    const recentScores = tf.matMul(groupedQ, key, false, true)
    let scores = (
      settled
        ? tf.concat([tf.matMul(groupedQ, settled.key, false, true), recentScores], 3)
        : recentScores
    ).reshape([batch, nq, numQueries, numKeys])
    // a single query sees all keys: the cache holds at most slidingWindow - 1, see attendWithCache
    if (this.useCausalMask && numQueries > 1)
      scores = scores.add(causalAdder(numQueries, numCached, this.slidingWindow))
    const weights = tf.softmax(scores).reshape([batch, nkv, groupSize * numQueries, numKeys])
    const weigh = (values: tf.Tensor, start: number) =>
      tf.matMul(weights.slice([0, 0, 0, start], [-1, -1, -1, values.shape[2]!]), values)
    let attended = (
      settled ? weigh(settled.value, 0).add(weigh(value, numSettled)) : tf.matMul(weights, value)
    ).reshape([batch, nq, numQueries, h]) // [B, nq, T, H]
    if (this.gate) {
      const gate = flat.matMul(this.gate.read()).sigmoid().reshape([batch, numQueries, nq, 1])
      attended = attended.mul(toHeadsFirst(gate))
    }
    const output = toHeadsFirst(attended)
      .reshape([-1, nq * h])
      .matMul(this.kernels.output.read().reshape([nq * h, dim]))
      .reshape([batch, numQueries, dim])
    return { output, key, value, numPositions: offset + numQueries, settled }
  }

  // Moves the recent keys and values to the settled ones if there are too many. Several new positions (part of a
  // prompt): all in one, their scores are larger than the keys and values. Always new settled tensors (clones share
  // the data): the caller disposes those of the previous cache
  private splitCache(cached: CachedKeysValues | undefined, numQueries: number) {
    if (!cached) return {}
    const { key, value, settled } = cached
    const joined = () =>
      settled
        ? { key: tf.concat([settled.key, key], 2), value: tf.concat([settled.value, value], 2) }
        : { key: key.clone(), value: value.clone() }
    if (this.slidingWindow || numQueries > 1) return { recent: joined() }
    if (key.shape[2]! >= MAX_RECENT) return { settled: joined() }
    return {
      settled: settled && { key: settled.key.clone(), value: settled.value.clone() },
      recent: { key, value },
    }
  }

  // cos and sin of the rotation angles for the positions 0 .. (at least) numPositions - 1 [positions, headDim]:
  // position * 1 / maxWavelength^(2i / headDim) for i < headDim / 2, repeated for the 2nd half of the features.
  // Partial RoPE: 0 for the last i (not rotated), the others are the same as for the full RoPE.
  // The table is kept: at first for the sequence length of the model, doubled for longer texts
  private getRope(numPositions: number) {
    if (!this.rope || this.rope.cos.shape[0] < numPositions) {
      if (this.rope) tf.dispose([this.rope.cos, this.rope.sin])
      const size = Math.max(numPositions, this.seqLen, 2 * (this.rope?.cos.shape[0] ?? 0))
      const half = this.headDim / 2
      const numRotated = Math.floor(Math.floor(this.ropePartialFactor * this.headDim) / 2)
      const [cos, sin] = [
        new Float32Array(size * this.headDim),
        new Float32Array(size * this.headDim),
      ]
      for (let p = 0; p < size; p++) {
        for (let i = 0; i < half; i++) {
          const angle = i < numRotated ? p / this.ropeMaxWavelength ** ((2 * i) / this.headDim) : 0
          for (const j of [i, i + half]) {
            cos[p * this.headDim + j] = Math.cos(angle)
            sin[p * this.headDim + j] = Math.sin(angle)
          }
        }
      }
      this.rope = {
        cos: tf.keep(tf.tensor2d(cos, [size, this.headDim])),
        sin: tf.keep(tf.tensor2d(sin, [size, this.headDim])),
      }
    }
    return this.rope
  }

  override dispose() {
    if (this.rope) tf.dispose([this.rope.cos, this.rope.sin])
    this.rope = undefined
    return super.dispose()
  }

  override getConfig(): tf.serialization.ConfigDict {
    const config = {
      headDim: this.headDim,
      numQueryHeads: this.numQueryHeads,
      numKeyValueHeads: this.numKeyValueHeads,
      useBias: false,
      useHeadGate: this.useHeadGate,
      slidingWindow: this.slidingWindow,
      ropeMaxWavelength: this.ropeMaxWavelength,
      ropePartialFactor: this.ropePartialFactor,
      qkNormEpsilon: this.qkNormEpsilon,
    }
    return { ...super.getConfig(), ...config }
  }
}

// rotates the pairs of features (i, i + headDim / 2) of x [B, T, N, H] by the angles of the positions offset ..
// (cos, sin: the tables [positions, H] from position 0 on): x * cos + [-x2, x1] * sin, as keras_hub's RotaryEmbedding
// and Hugging Face's rotate_half. WebGPU: a single program (see fused.ts)
function applyRope(x: tf.Tensor, cos: tf.Tensor, sin: tf.Tensor, offset: number) {
  if (canFuseRope(x, cos)) return fusedRope(x, cos, sin, offset)
  const numTokens = x.shape[1]!
  return tf.tidy(() =>
    applyRopeOps(x, sliceTable(cos, offset, numTokens), sliceTable(sin, offset, numTokens)),
  )
}

// cos, sin: [T, H] for the positions of x
export function applyRopeOps(x: tf.Tensor, cos: tf.Tensor, sin: tf.Tensor) {
  return tf.tidy(() => {
    const [numPositions, headDim] = cos.shape
    const [x1, x2] = tf.split(x, 2, -1)
    const rotated = tf.concat([x2.neg(), x1], -1)
    const shape = [1, numPositions, 1, headDim] // broadcast over batch and heads
    return x.mul(cos.reshape(shape)).add(rotated.mul(sin.reshape(shape)))
  })
}

tf.serialization.registerClass(RotaryGroupQueryAttentionLayer)
