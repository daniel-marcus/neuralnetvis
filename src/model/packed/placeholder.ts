import * as tf from "@tensorflow/tfjs"

// Initial values of weights that are replaced right after the model was created: tfjs would fill them with random
// numbers or zeros first (float32: several times the memory of the 4-bit weights)

// no memory is allocated as long as the values are not used
class Placeholder extends tf.serialization.Serializable {
  static className = "Placeholder"

  apply(shape: number[], dtype: tf.DataType = "float32") {
    const backend = tf.backend()
    const dataId = backend.write(null as unknown as tf.BackendValues, shape, dtype)
    return tf.engine().makeTensorFromDataId(dataId, shape, dtype, backend)
  }

  getConfig() {
    return {}
  }
}

tf.serialization.registerClass(Placeholder)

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
