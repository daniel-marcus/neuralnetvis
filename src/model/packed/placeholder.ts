import * as tf from "@tensorflow/tfjs"

// Initial values of weights that are replaced right after the model was created: tfjs would fill them with random
// numbers or zeros first (float32: several times the memory of the 4-bit weights)

const placeholders = new WeakSet<object>() // data ids

// no memory is allocated as long as the values are not used
class Placeholder extends tf.serialization.Serializable {
  static className = "Placeholder"

  apply(shape: number[], dtype: tf.DataType = "float32") {
    const backend = tf.backend()
    const dataId = backend.write(null as unknown as tf.BackendValues, shape, dtype)
    placeholders.add(dataId)
    return tf.engine().makeTensorFromDataId(dataId, shape, dtype, backend)
  }

  getConfig() {
    return {}
  }
}

tf.serialization.registerClass(Placeholder)

// weights without values: they can't be read or used
export const isPlaceholder = (weight: tf.Tensor) => placeholders.has(weight.dataId)

// e.g. a preview: only the layers, nothing can be computed
export const hasPlaceholders = (model: tf.LayersModel) =>
  model.weights.some((w) => isPlaceholder(w.read()))

interface LayerJson {
  class_name: string
  config: Record<string, unknown>
}

const INITIALIZERS: Record<string, string> = {
  Dense: "kernel_initializer",
  ReversibleEmbedding: "embeddings_initializer",
  RotaryGroupQueryAttention: "kernel_initializer",
}

// modelTopology of a model.json, with placeholders for the large weights (tf.loadLayersModel)
export function withPlaceholders(modelTopology: object) {
  const topology = structuredClone(modelTopology) as { config: { layers: LayerJson[] } }
  for (const { class_name, config } of topology.config.layers) {
    const key = INITIALIZERS[class_name]
    if (key) config[key] = { class_name: Placeholder.className, config: {} }
  }
  return topology
}
