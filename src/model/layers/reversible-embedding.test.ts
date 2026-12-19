import { describe, expect, it } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { ReversibleEmbedding } from "./reversible-embedding"

describe("ReversibleEmbedding", () => {
  it("should be disposed with the model, although it is used twice", () => {
    const { numTensors } = tf.memory()
    const embedding = ReversibleEmbedding.constructorFunc({ inputDim: 5, outputDim: 3 })
    const input = tf.input({ shape: [4], dtype: "int32" })
    const hidden = tf.layers.dense({ units: 3 }).apply(embedding.apply(input))
    const output = embedding.apply(hidden) as tf.SymbolicTensor
    const model = tf.model({ inputs: input, outputs: output })
    expect(output.shape).toEqual([null, 4, 5])
    expect(tf.memory().numTensors).toBeGreaterThan(numTensors)
    model.dispose()
    expect(tf.memory().numTensors).toBe(numTensors)
  })
})
