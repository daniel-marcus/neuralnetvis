import { describe, expect, it } from "vitest"
import * as tf from "@tensorflow/tfjs"
import "../layers" // registers the custom layers
import { getNeuronWeights } from "../weights"
import { hasPlaceholders, withPlaceholders } from "./placeholder"

describe("hasPlaceholders", () => {
  const input = tf.input({ shape: [4] })
  const output = tf.layers.dense({ units: 3, useBias: false }).apply(input) as tf.SymbolicTensor
  const model = tf.model({ inputs: input, outputs: output })
  const modelTopology = model.toJSON(undefined, false) as object
  const load = (topology: object) =>
    tf.loadLayersModel(tf.io.fromMemory({ modelTopology: topology }))

  it("is true until the model has weights, until then neurons have none", async () => {
    const preview = await load(withPlaceholders(modelTopology))
    expect(hasPlaceholders(preview)).toBe(true)
    expect(getNeuronWeights(preview.layers[1], 0)).toEqual({})
    preview.setWeights(model.getWeights())
    expect(hasPlaceholders(preview)).toBe(false)
    expect(getNeuronWeights(preview.layers[1], 0).weights).toHaveLength(4)
  })

  it("is false for models with initial weights", async () => {
    expect(hasPlaceholders(await load(modelTopology))).toBe(false)
  })
})
