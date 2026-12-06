import * as tf from "@tensorflow/tfjs"
import type { Initializer } from "@tensorflow/tfjs-layers/dist/initializers"
import type { Activation } from "@tensorflow/tfjs-layers/dist/activations"

// Lookups in tfjs' public class registry instead of the internal helpers of tfjs-layers (getInitializer etc.): the
// deep imports of tfjs-layers would load a 2nd copy of its classes in Node (the ESM files besides the CJS bundle)

type Identifier = string | tf.serialization.ConfigDict

function deserialize<T>(identifier: Identifier, kind: string): T {
  const { className, config = {} } =
    typeof identifier === "string"
      ? { className: identifier, config: {} }
      : (identifier as { className: string; config?: tf.serialization.ConfigDict })
  const entry = tf.serialization.SerializationMap.getMap().classNameMap[className]
  if (!entry) throw new Error(`Unknown ${kind}: ${className}`)
  const [cls, fromConfig] = entry
  return fromConfig(cls, config) as T
}

// name ("glorotUniform" -> class GlorotUniform) or {className, config}
export function getInitializer(identifier: Identifier): Initializer {
  const name =
    typeof identifier === "string" ? identifier[0].toUpperCase() + identifier.slice(1) : identifier
  return deserialize(name, "initializer")
}

// GlorotUniform etc. are serialized as VarianceScaling (their getClassName)
export function serializeInitializer(initializer: Initializer): tf.serialization.ConfigDict {
  return { className: initializer.getClassName(), config: initializer.getConfig() }
}

// activations are registered under their lowercase names ("relu", "linear")
export function getActivation(identifier: Identifier = "linear"): Activation {
  return deserialize(identifier, "activation")
}

export function serializeActivation(activation: Activation): string {
  return activation.getClassName()
}

// marks our subclasses that replace a tfjs class under the same name (e.g. LayerNormalization)
const OWN_SUBCLASS = Symbol.for("neuralnetvis.ownSubclass")

// tfjs' class registered under the className, skipping our own subclasses: they may be from an earlier
// evaluation of their module (tests), the registry persists
export function getTfjsClass<T>(className: string): T {
  let cls = tf.serialization.SerializationMap.getMap().classNameMap[className]?.[0] as unknown
  while (cls && Object.hasOwn(cls, OWN_SUBCLASS)) cls = Object.getPrototypeOf(cls)
  if (!cls) throw new Error(`Unknown class: ${className}`)
  return cls as T
}

// for subclasses that replace the registered tfjs class
export function markOwnSubclass(cls: object) {
  Object.defineProperty(cls, OWN_SUBCLASS, { value: true })
}
