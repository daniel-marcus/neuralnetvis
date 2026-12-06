import { describe, it, expect } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { skipIdentityTransposes } from "./skip-identity-transposes"

describe("skipIdentityTransposes", () => {
  skipIdentityTransposes(tf.getBackend())
  skipIdentityTransposes(tf.getBackend()) // twice: wrapped once

  it("should return the input's data for an identity permutation", () => {
    const x = tf.tensor2d([1, 2, 3, 4, 5, 6], [2, 3])
    const y = tf.transpose(x, [0, 1])
    expect(y.dataId).toBe(x.dataId)
    x.dispose() // y keeps the data
    expect(y.arraySync()).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ])
    y.dispose()
  })

  it("should still transpose other permutations", () => {
    const x = tf.tensor2d([1, 2, 3, 4, 5, 6], [2, 3])
    expect(tf.transpose(x, [1, 0]).arraySync()).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ])
  })

  // tfjs-layers' dot() transposes the kernel with perm [0, 1] for inputs with rank > 2
  it("should compute Dense on sequences", () => {
    const dense = tf.layers.dense({ units: 4, activation: "relu" })
    const x = tf.randomNormal([2, 3, 5]) // [batch, steps, features]
    const y = dense.apply(x) as tf.Tensor
    const [kernel, bias] = dense.getWeights()
    const expected = x.reshape([-1, 5]).matMul(kernel).add(bias).relu().reshape([2, 3, 4])
    expect(y.sub(expected).abs().max().dataSync()[0]).toBeLessThan(1e-5)
  })
})
