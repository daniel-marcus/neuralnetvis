import * as tf from "@tensorflow/tfjs"
import type { LayerArgs } from "@tensorflow/tfjs-layers/dist/engine/topology"
import type { Initializer } from "@tensorflow/tfjs-layers/dist/initializers"
import type { Kwargs } from "@tensorflow/tfjs-layers/dist/types"
import { getUnits } from "@/neuron-layers/helpers"
import { getInitializer, serializeInitializer } from "./registry"
import type { GetInputRangeFunc, LayerDef } from "./types"

// Self-attention as Keras' MultiHeadAttention (mha(x, x), attention over the sequence axis), with the same
// weights and config (also of tfjs' MultiHeadAttention, which isn't part of the public API of tfjs).
// The projections are single matMuls (Keras/tfjs: einsum, which tfjs implements as broadcast multiply + sum).
// reference: https://github.com/keras-team/keras/blob/v3.15.1/keras/src/layers/attention/multi_head_attention.py

export interface MultiHeadAttentionArgs extends LayerArgs {
  numHeads: number
  keyDim: number
  valueDim?: number // default: keyDim
  dropout?: number
  useBias?: boolean
  outputShape?: number | number[] | null // only null (the input's last dim)
  attentionAxes?: number | number[] | null // only the sequence axis: [1] or null
  kernelInitializer?: string | tf.serialization.ConfigDict
  biasInitializer?: string | tf.serialization.ConfigDict
  kernelRegularizer?: unknown // only null
  biasRegularizer?: unknown // only null
  activityRegularizer?: unknown // only null
  kernelConstraint?: unknown // only null
  biasConstraint?: unknown // only null
}

type Input = tf.Tensor | tf.SymbolicTensor
const toList = <T>(x: T | T[]) => (Array.isArray(x) ? x : [x])
const toHeadsFirst = (t: tf.Tensor) => t.transpose([0, 2, 1, 3]) // [B, T, N, H] <-> [B, N, T, H]

// e.g. LoRA training trims each batch to its longest sample (see toTensors): a new length in almost every step
const MAX_CAUSAL_MASKS = 4

export const PROJECTION_NAMES = ["query", "key", "value", "output"] as const
export type ProjectionName = (typeof PROJECTION_NAMES)[number]

// a projection computed as a single matMul [n, inDim] x [inDim, outDim],
// delta: added to the matMul result before the bias, e.g. a low-rank update of the kernel (LoRA, see model/lora)
export interface Projection {
  readonly inDim: number
  readonly outDim: number
  delta?: ProjectionDelta
}
export type ProjectionDelta = (x: tf.Tensor2D) => tf.Tensor2D // [n, inDim] -> [n, outDim]

type ProjectionWeights = Projection & { kernel: tf.LayerVariable; bias?: tf.LayerVariable }

const unsupported = (name: string) => {
  throw new Error(`MultiHeadAttention: ${name} is not supported`)
}

class MultiHeadAttentionLayer extends tf.layers.Layer {
  static className = "MultiHeadAttention"
  private numHeads: number
  private keyDim: number
  private valueDim: number
  private dropout: number
  private useBias: boolean
  private kernelInitializer: Initializer
  private biasInitializer: Initializer
  private queryShape: tf.Shape | null = null // = key and value shape (self-attention), in the config
  // Keras: mha(x, x, use_causal_mask=True). tfjs stores call kwargs on the node (and serializes them),
  // but predict/evaluate/fit don't pass them to call(), so keep it on the layer
  private useCausalMask = false
  private projections?: Record<ProjectionName, ProjectionWeights>
  // the causal mask only depends on the sequence length: computed once instead of in every call, the most
  // recently used lengths
  private causalMasks = new Map<number, tf.Tensor>()

  get isCausal() {
    return this.useCausalMask
  }

  constructor(args: MultiHeadAttentionArgs) {
    super(args)
    if (args.outputShape != null) unsupported("output_shape")
    const axes = args.attentionAxes == null ? [1] : toList(args.attentionAxes)
    if (axes.length !== 1 || axes[0] !== 1) unsupported("attention_axes other than [1]")
    const regularizers = [args.kernelRegularizer, args.biasRegularizer, args.activityRegularizer]
    if (regularizers.some((r) => r != null)) unsupported("a regularizer")
    if (args.kernelConstraint != null || args.biasConstraint != null) unsupported("a constraint")
    this.numHeads = args.numHeads
    this.keyDim = args.keyDim
    this.valueDim = args.valueDim ?? args.keyDim
    this.dropout = args.dropout ?? 0
    this.useBias = args.useBias ?? true
    this.kernelInitializer = getInitializer(args.kernelInitializer ?? "glorotUniform")
    this.biasInitializer = getInitializer(args.biasInitializer ?? "zeros")
  }

  // weights as the EinsumDense sublayers of Keras/tfjs (in this order, see import-keras.ts and safetensors/gpt2.ts)
  override build(inputShape: tf.Shape | tf.Shape[]): void {
    const shape = (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape
    this.queryShape = shape
    const dim = shape[shape.length - 1] as number
    const [n, k, v] = [this.numHeads, this.keyDim, this.valueDim]
    // kernel [inDim..., outDim...], bias [outDim...]
    const add = (
      name: ProjectionName,
      inShape: number[],
      outShape: number[],
    ): ProjectionWeights => {
      const [inDim, outDim] = [inShape, outShape].map((s) => s.reduce((a, b) => a * b, 1))
      const kernelShape = [...inShape, ...outShape]
      const kernel = this.addWeight(
        `${name}_dense/kernel`,
        kernelShape,
        "float32",
        this.kernelInitializer,
      )
      const bias = this.useBias
        ? this.addWeight(`${name}_dense/bias`, outShape, "float32", this.biasInitializer)
        : undefined
      return { inDim, outDim, kernel, bias }
    }
    this.projections = {
      query: add("query", [dim], [n, k]),
      key: add("key", [dim], [n, k]),
      value: add("value", [dim], [n, v]),
      output: add("output", [n, v], [dim]),
    }
    this.built = true
  }

  // self-attention only: [x, x] (as in Keras) is a single graph input. With [x, x], tfjs' executor disposes
  // x too early in predict/evaluate ("Tensor is disposed")
  override apply(inputs: Input | Input[], kwargs: Kwargs = {}) {
    if (kwargs.useCausalMask) this.useCausalMask = true
    const [query, value, key] = toList(inputs)
    const isSelfAttention = (!value || value === query) && (!key || key === query)
    if (!isSelfAttention) throw new Error("MultiHeadAttention: only self-attention is supported")
    return super.apply(query, kwargs)
  }

  override computeOutputShape(inputShape: tf.Shape | tf.Shape[]) {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape
  }

  override call(inputs: tf.Tensor | tf.Tensor[], kwargs: Kwargs = {}): tf.Tensor {
    return tf.tidy(() => {
      const x = toList(inputs)[0]
      return this.attend(x, { causal: this.useCausalMask, training: !!kwargs.training }).output
    })
  }

  /**
   * Self-attention of new positions x [B, T, D] to the cached positions and themselves (KV cache, see
   * IncrementalActivations), with a causal mask. Returns the output [B, T, D] and the keys and values of all
   * positions [B, N, S, H].
   */
  attendWithCache(x: tf.Tensor, cached?: CachedKeysValues) {
    const { output, key, value } = this.attend(x, { causal: true, cached })
    return { output, key, value }
  }

  // [batch, numHeads, queryLength, keyLength]
  getAttentionScores(x: tf.Tensor) {
    return tf.tidy(() => this.attend(x, { causal: this.useCausalMask }).scores)
  }

  getProjections() {
    return this.projections as Record<ProjectionName, Projection> | undefined
  }

  private attend(
    x: tf.Tensor, // [B, T, D]
    {
      causal,
      cached,
      training = false,
    }: { causal: boolean; cached?: CachedKeysValues; training?: boolean },
  ) {
    const { query, key, value, output } = this.projections!
    const [batch, numQueries] = x.shape as [number, number, number]
    const flat = x.reshape([-1, x.shape[2]!]) as tf.Tensor2D
    const project = (p: ProjectionWeights, headDim: number) =>
      toHeadsFirst(projectFlat(p, flat).reshape([batch, numQueries, this.numHeads, headDim])) // [B, N, T, H]

    const [newKey, newValue] = [project(key, this.keyDim), project(value, this.valueDim)]
    const keys = cached ? tf.concat([cached.key, newKey], 2) : newKey // [B, N, S, H]
    const values = cached ? tf.concat([cached.value, newValue], 2) : newValue
    const q = project(query, this.keyDim).mul(1 / Math.sqrt(this.keyDim))
    let scores = tf.matMul(q, keys, false, true) // [B, N, T, S]
    const offset = cached?.key.shape[2] ?? 0 // position of the first query
    if (causal && numQueries > 1) {
      scores = scores.add(
        offset ? causalAdder(numQueries, offset) : this.getCausalAdder(numQueries),
      )
    }
    scores = tf.softmax(scores) // over S
    const dropped = training && this.dropout > 0 ? tf.dropout(scores, this.dropout) : scores
    const attended = toHeadsFirst(tf.matMul(dropped, values)) // [B, T, N, H]
    const flatAttended = attended.reshape([-1, this.numHeads * this.valueDim]) as tf.Tensor2D
    const out = projectFlat(output, flatAttended).reshape([batch, numQueries, -1])
    return { output: out, key: keys, value: values, scores }
  }

  // [T, T]
  private getCausalAdder(length: number) {
    let adder = this.causalMasks.get(length)
    if (adder) {
      this.causalMasks.delete(length) // Map in insertion order: last = most recently used
    } else {
      adder = tf.keep(tf.tidy(() => causalAdder(length, 0)))
      if (this.causalMasks.size >= MAX_CAUSAL_MASKS) {
        // safe to dispose: only used within a call, the tape keeps clones of the inputs for the gradients
        const [oldestLength, oldest] = this.causalMasks.entries().next().value!
        oldest.dispose()
        this.causalMasks.delete(oldestLength)
      }
    }
    this.causalMasks.set(length, adder)
    return adder
  }

  override dispose() {
    tf.dispose([...this.causalMasks.values()])
    this.causalMasks.clear()
    return super.dispose()
  }

  override getConfig(): tf.serialization.ConfigDict {
    const config = {
      numHeads: this.numHeads,
      keyDim: this.keyDim,
      valueDim: this.valueDim,
      dropout: this.dropout,
      useBias: this.useBias,
      outputShape: null,
      attentionAxes: [1],
      kernelInitializer: serializeInitializer(this.kernelInitializer),
      biasInitializer: serializeInitializer(this.biasInitializer),
      kernelRegularizer: null,
      biasRegularizer: null,
      activityRegularizer: null,
      kernelConstraint: null,
      biasConstraint: null,
      queryShape: this.queryShape,
      keyShape: this.queryShape,
      valueShape: this.queryShape,
    }
    return { ...super.getConfig(), ...config }
  }
}

// x [n, inDim] -> [n, outDim]
function projectFlat({ kernel, bias, inDim, outDim, delta }: ProjectionWeights, x: tf.Tensor2D) {
  let y = tf.matMul(x, kernel.read().reshape([inDim, outDim]))
  if (delta) y = y.add(delta(x))
  if (bias) y = y.add(bias.read().reshape([outDim]))
  return y
}

// query, key, value and output projections of a MultiHeadAttention layer (undefined if not built yet)
export function getProjections(layer: tf.layers.Layer) {
  // not instanceof: classes from the registry may come from another evaluation of this module (tests)
  const mha = layer as Partial<Pick<MultiHeadAttentionLayer, "getProjections">>
  return layer.getClassName() === "MultiHeadAttention" ? mha.getProjections?.() : undefined
}

// keys and values of all positions so far [B, N, S, H], with a sliding window only of the last ones: numPositions is
// the number of all positions (default: S)
export interface CachedKeysValues {
  key: tf.Tensor
  value: tf.Tensor
  numPositions?: number
  // long texts: the keys and values before those, so that a new token doesn't copy all of them (see
  // RotaryGroupQueryAttention)
  settled?: { key: tf.Tensor; value: tf.Tensor }
}

// [T, S] added to the scores: 0 for the keys up to each query (offset + i), -1e9 for later ones and, with a sliding
// window, for those before the last slidingWindow keys (incl. the query's own). offset: number of cached keys,
// with a sliding window less than its size
export function causalAdder(
  numQueries: number,
  offset: number,
  slidingWindow: number | null = null,
) {
  // keys before the window: i - j > numLower (-1: no limit, at most the number of rows)
  const numLower = slidingWindow ? Math.min(slidingWindow - 1 - offset, numQueries) : -1
  const allowed = tf.linalg.bandPart(tf.ones([numQueries, offset + numQueries]), numLower, offset)
  return tf.scalar(1).sub(allowed).mul(-1e9)
}

// each neuron is connected to all neurons at the positions (e.g. tokens) it can attend to:
// with a causal mask these are the positions up to its own, otherwise the whole previous layer
export const getAttentionInputRange: GetInputRangeFunc = (l, nIdx, prevLayer) => {
  const outputShape = l.outputShape as number[]
  const prevShape = prevLayer.outputShape as number[]
  const prevUnits = getUnits(prevLayer)
  const { isCausal } = l as { isCausal?: boolean }
  const isSequence = outputShape.length === 3 && prevShape.length === 3
  if (!isCausal || !isSequence) return { start: 0, length: prevUnits }
  const position = Math.floor(nIdx / outputShape[2])
  const numPositions = Math.min(position + 1, prevShape[1])
  return { start: 0, length: numPositions * prevShape[2] }
}

export const MultiHeadAttention: LayerDef<"MultiHeadAttention"> = {
  constructorFunc: (config) => new MultiHeadAttentionLayer(config),
  defaultConfig: {
    numHeads: 1,
    keyDim: 32,
  },
  isUserAddable: false,
  getInputRange: getAttentionInputRange,
  hasRegionInputsOnly: true, // TODO: connections to the attended positions (attention scores)
}

tf.serialization.registerClass(MultiHeadAttentionLayer)
