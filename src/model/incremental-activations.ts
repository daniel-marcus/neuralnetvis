import * as tf from "@tensorflow/tfjs"
import { getExecutionOrder } from "./get-layer-activations"
import { ZeroPadding1DLayer } from "./layers/zero-padding1d"
import type { CachedKeysValues } from "./layers/multi-head-attention"

// decoder-only transformers (tweets, TinyStories, GPT-2, LFM2): only the attention layers and the causal
// convolutions (ZeroPadding1D + DepthwiseConv1D) mix positions
const SUPPORTED_LAYERS = new Set([
  "InputLayer",
  "Embedding",
  "ReversibleEmbedding",
  "PositionEmbedding",
  "MultiHeadAttention",
  "RotaryGroupQueryAttention",
  "LayerNormalization",
  "RMSNormalization",
  "Dense",
  "Dropout",
  "Activation",
  "Add",
  "Multiply",
  "ZeroPadding1D",
  "DepthwiseConv1D",
])

// MultiHeadAttention, RotaryGroupQueryAttention
type CachedAttentionLayer = tf.layers.Layer & {
  attendWithCache: (
    x: tf.Tensor,
    cached?: CachedKeysValues,
  ) => CachedKeysValues & { output: tf.Tensor }
}
const isCachedAttention = (layer: tf.layers.Layer): layer is CachedAttentionLayer =>
  typeof (layer as Partial<CachedAttentionLayer>).attendWithCache === "function"

// everything that depends on the text so far
interface TextState {
  tokens: number[]
  rows: Map<tf.SymbolicTensor, tf.Tensor> // [1, L, ...]: the positions so far
  cache: Map<tf.layers.Layer, CachedKeysValues> // per attention layer
  convInputs: Map<tf.layers.Layer, tf.Tensor> // per ZeroPadding1D: its last inputs [1, before, C]
}

const createState = (): TextState => ({
  tokens: [],
  rows: new Map(),
  cache: new Map(),
  convInputs: new Map(),
})

const UNKNOWN_TOKEN = -1 // still on the GPU, never the start of another text

const copy = (t: tf.Tensor) => tf.keep(t.clone()) // shares the data

const mapCache = (
  { key, value, settled, numPositions }: CachedKeysValues,
  f: (t: tf.Tensor) => tf.Tensor,
): CachedKeysValues => ({
  key: f(key),
  value: f(value),
  settled: settled && { key: f(settled.key), value: f(settled.value) },
  numPositions,
})

const disposeCache = ({ key, value, settled }: CachedKeysValues) =>
  tf.dispose([key, value, ...(settled ? [settled.key, settled.value] : [])])

function copyState({ tokens, rows, cache, convInputs }: TextState): TextState {
  return {
    tokens: [...tokens],
    rows: new Map([...rows].map(([key, t]) => [key, copy(t)])),
    cache: new Map([...cache].map(([key, c]) => [key, mapCache(c, copy)])),
    convInputs: new Map([...convInputs].map(([key, t]) => [key, copy(t)])),
  }
}

function disposeState({ rows, cache, convInputs }: TextState) {
  tf.dispose([...rows.values(), ...convInputs.values()])
  for (const c of cache.values()) disposeCache(c)
}

const isPrefix = (start: number[], tokens: number[]) =>
  start.length <= tokens.length && start.every((token, i) => token === tokens[i])

// the new positions of a text, see setTap
export interface TappedRows {
  start: number // the first new position
  rows: tf.Tensor[] // [1, T, ...] per tapped output, disposed after the call
  output: tf.Tensor // the last position of the first requested output [1, 1, ...], disposed after the call
  tokens: readonly number[] // of the text, incl. the new ones. -1: still on the GPU, replaced as soon as it's known
}

// receives layer outputs that are computed anyway, e.g. to show them while a text is generated
export interface Tap {
  outputs: tf.SymbolicTensor[]
  onRows: (rows: TappedRows) => void
}

interface IncrementalOptions {
  // only the last position of the outputs [1, 1, ...] is needed (text generation): the layers that compute each
  // position on its own before a single output, e.g. the projection to the vocabulary, skip the other positions
  isLastOnly?: boolean
  // false: the previous positions of the outputs are not kept (only of the model output), use advance() instead of
  // update(), e.g. if they are already in the buffers of the scene
  keepRows?: boolean
}

/**
 * Activations of the visualized layers for a growing text (autocomplete, typing at the end): only the new
 * positions are computed, the previous ones are kept. The attention layers cache the keys and values of all
 * positions so far (KV cache), the causal paddings of convolutions the last positions before the new ones,
 * the other layers compute each position on its own. An edited text starts over, or continues from the
 * checkpoint if it still starts with the same tokens (the state can't be shortened to any other position: the caches
 * of convolutions and sliding windows only have the last positions).
 * Only the text's tokens are computed: padding positions are zeros (full forward pass: padding tokens).
 */
export class IncrementalActivations {
  private state = createState()
  private checkpoint?: TextState
  private order: tf.SymbolicTensor[]
  private isLastOnly: boolean
  private keepRows: boolean
  private lastOnlyStart?: tf.SymbolicTensor // isLastOnly: only the last position of it is used
  private isDisposed = false
  private tap?: Tap

  constructor(
    private model: tf.LayersModel,
    private outputs: tf.SymbolicTensor[], // all visualized layers
    { isLastOnly = false, keepRows = true }: IncrementalOptions = {},
  ) {
    this.order = getExecutionOrder(isLastOnly ? outputs : model.outputs)
    this.isLastOnly = isLastOnly
    this.keepRows = keepRows
    if (isLastOnly && outputs.length === 1) this.lastOnlyStart = getPositionwiseStart(outputs[0])
    const unsupported = this.order.find((t) => !isSupported(t))
    if (unsupported) throw new Error(`${unsupported.sourceLayer.getClassName()} not supported`)
  }

  // From now on, the tap gets the new positions of its outputs. The state doesn't depend on it: it can change with
  // every token. The layers of lastOnlyStart compute all new positions then
  setTap(tap?: Tap) {
    if (tap === this.tap) return
    if (tap?.outputs.some((o) => !this.order.includes(o))) {
      throw new Error("the outputs of the tap are not computed")
    }
    this.tap = tap
  }

  // the computed text and the one of the checkpoint
  getTexts() {
    return {
      text: [...this.state.tokens],
      checkpoint: this.checkpoint && [...this.checkpoint.tokens],
    }
  }

  // number of tokens that don't have to be computed again
  countCached(tokens: number[]) {
    return this.getReusable(tokens)?.tokens.length ?? 0
  }

  private getReusable(tokens: number[]) {
    return [this.state, this.checkpoint].find((s) => s && isPrefix(s.tokens, tokens))
  }

  // later texts that start with the current one can continue from here. Replaces the last checkpoint
  setCheckpoint() {
    if (this.isDisposed) return
    if (this.checkpoint) disposeState(this.checkpoint)
    this.checkpoint = copyState(this.state)
  }

  // [1, seqLen, ...] for the requested outputs, the model output only at the last token [1, 1, ...]
  // undefined if disposed in the meantime (e.g. new model)
  update(tokens: number[], requested: tf.SymbolicTensor[]): tf.Tensor[] | undefined {
    if (this.isDisposed) return
    if (!this.keepRows) throw new Error("keepRows is false: use advance()")
    const newTokens = this.prepare(tokens)
    if (newTokens.length) this.append(newTokens)
    const seqLen = this.model.inputs[0].shape[1]!
    return tf.tidy(() =>
      requested.map((output) => {
        const rows = this.state.rows.get(output)!
        if (this.hasLastRowOnly(output)) return rows.clone()
        const padding = rows.shape.map((size, axis) => [0, axis === 1 ? seqLen - size : 0])
        return tf.pad(rows, padding as [number, number][])
      }),
    )
  }

  // only the new positions of the outputs [1, T, ...], without the model output. start: the first new position, 0 if
  // the text started over. No rows if there are no new tokens. output: the model output at the last token [1, 1, ...]
  // undefined if disposed in the meantime (e.g. new model)
  advance(tokens: number[]): { start: number; rows: tf.Tensor[]; output: tf.Tensor } | undefined {
    if (this.isDisposed) return
    const newTokens = this.prepare(tokens)
    const start = this.state.tokens.length
    const rows = newTokens.length ? this.append(newTokens) : []
    return { start, rows, output: this.state.rows.get(this.model.outputs[0])!.clone() }
  }

  // The last position of the output for the tokens and one more that is still on the GPU [1, 1]: the next forward pass
  // can start before the token is known. setToken has to be called with it, then the text can be continued.
  // undefined if disposed in the meantime (e.g. new model)
  updateWithGpuToken(tokens: number[], token: tf.Tensor, output: tf.SymbolicTensor) {
    if (!this.hasLastRowOnly(output)) throw new Error("only for the last position of an output")
    if (!this.update(tokens, [])) return
    this.append([UNKNOWN_TOKEN], token)
    const stateTokens = this.state.tokens // the state can be another one when the token is known
    return {
      output: this.state.rows.get(output)!.clone(),
      setToken: (value: number) => void (stateTokens[tokens.length] = value),
    }
  }

  // the tokens that have to be computed to get from the state to the text
  private prepare(tokens: number[]) {
    const reusable = this.getReusable(tokens)
    if (!reusable) this.reset()
    else if (reusable !== this.state) {
      disposeState(this.state)
      this.state = copyState(reusable)
    }
    return tokens.slice(this.state.tokens.length)
  }

  // the model output (vocabulary size)
  private hasLastRowOnly(output: tf.SymbolicTensor) {
    return this.isLastOnly || output === this.model.outputs[0]
  }

  // returns the new rows that are not kept. gpuTokens [1, T]: the new tokens, if they are already on the GPU
  private append(newTokens: number[], gpuTokens?: tf.Tensor) {
    const { tap } = this
    const start = this.state.tokens.length
    const allRows = this.run(newTokens, gpuTokens)
    const newRows = allRows.slice(0, this.outputs.length)
    const tappedRows = allRows.slice(this.outputs.length)
    const notKept: tf.Tensor[] = []
    for (const [i, output] of this.outputs.entries()) {
      if (!this.keepRows && !this.hasLastRowOnly(output)) {
        notKept.push(newRows[i])
        continue
      }
      const prev = this.state.rows.get(output)
      const rows = tf.tidy(() =>
        this.hasLastRowOnly(output)
          ? newRows[i].slice([0, newRows[i].shape[1]! - 1], [1, 1])
          : prev
            ? tf.concat([prev, newRows[i]], 1)
            : newRows[i].clone(),
      )
      this.state.rows.set(output, rows)
      tf.dispose([prev, newRows[i]].filter((t) => !!t))
    }
    this.state.tokens.push(...newTokens)
    if (tap) {
      const [output] = this.outputs
      const last = tf.tidy(() => {
        const rows = this.state.rows.get(output)!
        return rows.slice([0, rows.shape[1]! - 1], [1, 1])
      })
      try {
        tap.onRows({ start, rows: tappedRows, output: last, tokens: this.state.tokens })
      } finally {
        tf.dispose([last, ...tappedRows])
      }
    }
    return notKept
  }

  // the outputs at the new positions [1, T, ...], then the ones of the tap. Walks the model graph with only the new
  // tokens
  private run(newTokens: number[], gpuTokens?: tf.Tensor) {
    const offset = this.state.tokens.length
    return tf.tidy(() => {
      const input = gpuTokens ?? tf.tensor2d([newTokens], [1, newTokens.length], "int32")
      const values = new Map<tf.SymbolicTensor, tf.Tensor>([[this.model.inputs[0], input]])
      for (const symbolic of this.order) {
        if (values.has(symbolic)) continue
        const layer = symbolic.sourceLayer
        const inputs = symbolic.inputs.map((t) => values.get(t)!)
        const className = layer.getClassName()
        const output = isCachedAttention(layer)
          ? this.attend(layer, inputs[0])
          : className === "PositionEmbedding"
            ? layer.apply(inputs, { startIndex: offset })
            : layer instanceof ZeroPadding1DLayer
              ? this.padCausal(layer, inputs[0])
              : layer.apply(inputs)
        const value = output as tf.Tensor
        const isCut = symbolic === this.lastOnlyStart && !this.tap
        values.set(symbolic, isCut ? value.slice([0, value.shape[1]! - 1], [1, 1]) : value)
      }
      // clone: an output can also be one of the tap, they are disposed separately
      const tapped = this.tap?.outputs.map((t) => values.get(t)!.clone()) ?? []
      return [...this.outputs.map((t) => values.get(t)!), ...tapped]
    })
  }

  private attend(layer: CachedAttentionLayer, x: tf.Tensor) {
    const { cache } = this.state
    const prev = cache.get(layer)
    const { output, ...next } = layer.attendWithCache(x, prev)
    cache.set(layer, mapCache(next, tf.keep))
    if (prev) disposeCache(prev)
    return output
  }

  // causal padding [before, 0] of the new positions x [1, T, C]: the inputs of the previous positions instead of
  // zeros (at the start of the text: zeros), so that the following DepthwiseConv1D (valid) computes the new ones
  private padCausal(layer: ZeroPadding1DLayer, x: tf.Tensor) {
    const [before] = layer.padding
    const { convInputs } = this.state
    const prev = convInputs.get(layer) ?? tf.zeros([1, before, x.shape[2]!])
    const padded = tf.concat([prev, x], 1)
    convInputs.set(layer, tf.keep(padded.slice([0, padded.shape[1]! - before], [1, before])))
    prev.dispose()
    return padded
  }

  reset() {
    disposeState(this.state)
    this.state = createState()
    if (this.checkpoint) disposeState(this.checkpoint)
    this.checkpoint = undefined
  }

  dispose() {
    this.reset()
    this.isDisposed = true
  }
}

// layers with one input that compute each position on its own
const POSITIONWISE_LAYERS = new Set([
  "Activation",
  "Dense",
  "Dropout",
  "LayerNormalization",
  "RMSNormalization",
  "ReversibleEmbedding",
])

// the first tensor before the output with only such layers in between
function getPositionwiseStart(output: tf.SymbolicTensor) {
  let start = output
  while (POSITIONWISE_LAYERS.has(start.sourceLayer.getClassName())) start = start.inputs[0]
  return start
}

// convolutions only after a causal padding (kernelSize - 1 before, none after), see padCausal
function isSupported({ sourceLayer: layer, inputs }: tf.SymbolicTensor) {
  const className = layer.getClassName()
  if (!SUPPORTED_LAYERS.has(className)) return false
  if (layer instanceof ZeroPadding1DLayer) return layer.padding[1] === 0
  if (className !== "DepthwiseConv1D") return true
  const padding = inputs[0]?.sourceLayer
  const { kernelSize } = layer as tf.layers.Layer & { kernelSize: number }
  return padding instanceof ZeroPadding1DLayer && padding.padding[0] === kernelSize - 1
}
