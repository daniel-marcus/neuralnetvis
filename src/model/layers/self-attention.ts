import * as tf from "@tensorflow/tfjs"
import type { Kwargs } from "@tensorflow/tfjs-layers/dist/types"

// Shared by the self-attention layers: MultiHeadAttention and RotaryGroupQueryAttention

type Input = tf.Tensor | tf.SymbolicTensor

export const toList = <T>(x: T | T[]) => (Array.isArray(x) ? x : [x])
export const toHeadsFirst = (t: tf.Tensor) => t.transpose([0, 2, 1, 3]) // [B, T, N, H] <-> [B, N, T, H]

export const getQueryShape = (inputShape: tf.Shape | tf.Shape[]) =>
  (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape

export abstract class SelfAttentionLayer extends tf.layers.Layer {
  // Keras: mha(x, x, use_causal_mask=True). tfjs stores call kwargs on the node (and serializes them),
  // but predict/evaluate/fit don't pass them to call(), so keep it on the layer
  protected useCausalMask = false

  get isCausal() {
    return this.useCausalMask
  }

  // self-attention only: [x, x] (as in Keras) is a single graph input. With [x, x], tfjs' executor disposes
  // x too early in predict/evaluate ("Tensor is disposed")
  override apply(inputs: Input | Input[], kwargs: Kwargs = {}) {
    if (kwargs.useCausalMask) this.useCausalMask = true
    const [query, value, key] = toList(inputs)
    const isSelfAttention = (!value || value === query) && (!key || key === query)
    if (!isSelfAttention)
      throw new Error(`${this.getClassName()}: only self-attention is supported`)
    return super.apply(query, kwargs)
  }

  override computeOutputShape(inputShape: tf.Shape | tf.Shape[]) {
    return getQueryShape(inputShape)
  }
}
