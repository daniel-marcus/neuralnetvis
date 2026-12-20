import { describe, expect, it } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { rmsNormGrads, ropeGrad } from "./fused"
import { rmsNormalizeOps } from "./rms-normalization"
import { applyRopeOps } from "./rotary-group-query-attention"

// the fused programs only run on WebGPU (scripts/webgpu-checks), their gradients are ops: against autograd here

async function expectClose(a: tf.Tensor, b: tf.Tensor) {
  expect(a.shape).toEqual(b.shape)
  const [x, y] = [await a.data(), await b.data()]
  const scale = Math.max(...Array.from(y, Math.abs), 1e-6)
  for (let i = 0; i < x.length; i++) expect(Math.abs(x[i] - y[i]) / scale).toBeLessThan(1e-5)
}

describe("gradients of the fused ops", () => {
  it("RMSNorm: w.r.t. the input and the scale", async () => {
    const epsilon = 1e-5
    const x = tf.randomNormal([2, 3, 8])
    const scale = tf.randomNormal([8])
    const dy = tf.randomNormal([2, 3, 8])
    const expected = tf.grads((a, s) => rmsNormalizeOps(a, s, epsilon))([x, scale], dy)
    const actual = rmsNormGrads(dy, x, scale, epsilon)
    for (const [i, grad] of actual.entries()) await expectClose(grad, expected[i])
  })

  it("RoPE: w.r.t. the input", async () => {
    const [numTokens, headDim] = [3, 8]
    const x = tf.randomNormal([1, numTokens, 2, headDim])
    const angles = tf.randomUniform([numTokens, headDim], 0, 6)
    const [cos, sin] = [angles.cos(), angles.sin()]
    const dy = tf.randomNormal(x.shape)
    const expected = tf.grad((a: tf.Tensor) => applyRopeOps(a, cos, sin))(x, dy)
    await expectClose(ropeGrad(dy, cos, sin), expected)
  })
})
