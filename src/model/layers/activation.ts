import * as tf from "@tensorflow/tfjs"
import type { LayerDef } from "./types"

export const Activation: LayerDef<"Activation"> = {
  constructorFunc: tf.layers.activation,
  defaultConfig: { activation: "relu" },
  isInvisible: true,
}

// Keras' "silu" (x * sigmoid(x), e.g. the gates of SwiGLU MLPs), in tfjs only as "swish". As tfjs' activations
// (apply + getConfig of its Activation base class, which isn't part of the public API)
class Silu extends tf.serialization.Serializable {
  static className = "silu"
  apply(x: tf.Tensor) {
    return tf.tidy(() => tf.sigmoid(x).mul(x))
  }
  getConfig(): tf.serialization.ConfigDict {
    return {}
  }
}

tf.serialization.registerClass(Silu)
