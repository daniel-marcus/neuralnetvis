import * as tf from "@tensorflow/tfjs"
import type { WebGPUBackend, WebGPUProgram } from "@tensorflow/tfjs-backend-webgpu"
import { webgpu_util } from "@tensorflow/tfjs-backend-webgpu"

// Fused WebGPU programs for RMSNorm and RoPE: one program instead of 6 to 8 tfjs ops, each of which costs JS and a
// dispatch on the GPU (LFM3-1.7B: ~740 of 1411 programs per generated token). The same values as the ops (another
// order of the sums), the gradients as formulas with ops (tf.customGrad, see the tests). Only WebGPU: the callers
// use the ops on other backends. Checked on real WebGPU in scripts/webgpu-checks (pnpm test:webgpu)

type Size3 = [number, number, number]

const allDims = (shape: number[]) => shape.map((_, i) => i)
const isWebGpu = () => tf.getBackend() === "webgpu"

// flat workgroup index: tfjs spreads large dispatches over x, y and z
const WORKGROUP_INDEX =
  "i32(workgroupId.z * numWorkgroups.x * numWorkgroups.y + workgroupId.y * numWorkgroups.x + workgroupId.x)"

function run(
  program: WebGPUProgram,
  inputs: tf.Tensor[],
  uniforms: { type: string; data: number[] }[],
) {
  const backend = tf.backend() as WebGPUBackend
  const out = backend.runWebGPUProgram(program, inputs, "float32", uniforms)
  return tf.engine().makeTensorFromTensorInfo(out)
}

// ---------------------------------------------------------------------------------------------------------------
// RMSNorm over the last axis: x / sqrt(mean(x^2) + epsilon) * scale

// one workgroup per row: the sum of squares in workgroup memory, then the normalized row
class RmsNormProgram implements WebGPUProgram {
  variableNames = ["X", "S"]
  variableComponents = [4, 4]
  outputComponent = 4
  outputShape: number[]
  shaderKey: string
  dispatchLayout: { x: number[] }
  dispatch: Size3
  workgroupSize: Size3
  uniforms = "numRows : i32, rowVecs : i32, epsilon : f32,"
  private threads: number

  constructor(shape: number[], numRows: number) {
    const rowVecs = shape.at(-1)! / 4
    this.threads = Math.min(256, Math.max(32, 2 ** Math.ceil(Math.log2(rowVecs))))
    this.outputShape = shape
    this.dispatchLayout = { x: allDims(shape) }
    this.workgroupSize = [this.threads, 1, 1]
    this.dispatch = [numRows, 1, 1]
    this.shaderKey = `rmsNorm_${this.threads}`
  }

  getUserCode() {
    const t = this.threads
    return `
      var<workgroup> partial : array<f32, ${t}>;
      fn main(index : i32) {
        let wg = ${WORKGROUP_INDEX};
        let row = min(wg, uniforms.numRows - 1); // no early return: barriers below
        let lane = i32(localIndex);
        let start = row * uniforms.rowVecs;
        var sum = 0.0;
        for (var j = lane; j < uniforms.rowVecs; j = j + ${t}) {
          let v = X[start + j];
          sum = sum + dot(v, v);
        }
        partial[lane] = sum;
        workgroupBarrier();
        for (var s = ${t / 2}; s > 0; s = s >> 1) {
          if (lane < s) {
            partial[lane] = partial[lane] + partial[lane + s];
          }
          workgroupBarrier();
        }
        let factor = inverseSqrt(partial[0] / f32(4 * uniforms.rowVecs) + uniforms.epsilon);
        if (wg < uniforms.numRows) {
          for (var j = lane; j < uniforms.rowVecs; j = j + ${t}) {
            result[start + j] = X[start + j] * factor * S[j];
          }
        }
      }
    `
  }
}

export const canFuseRmsNorm = (x: tf.Tensor, scale: tf.Tensor) =>
  isWebGpu() &&
  x.dtype === "float32" &&
  scale.dtype === "float32" &&
  x.shape.at(-1)! % 4 === 0 &&
  scale.size === x.shape.at(-1)

// x [..., D], scale [D]
export function fusedRmsNorm(x: tf.Tensor, scale: tf.Tensor, epsilon: number): tf.Tensor {
  const f = tf.customGrad((...args) => {
    const [input, s, save] = args as [tf.Tensor, tf.Tensor, tf.GradSaveFunc]
    save([input, s])
    const numRows = input.size / input.shape.at(-1)!
    const program = new RmsNormProgram(input.shape, numRows)
    const value = run(
      program,
      [input, s],
      [
        { type: "int32", data: [numRows] },
        { type: "int32", data: [input.shape.at(-1)! / 4] },
        { type: "float32", data: [epsilon] },
      ],
    )
    const gradFunc = (dy: tf.Tensor, [savedX, savedScale]: tf.Tensor[]) =>
      rmsNormGrads(dy, savedX, savedScale, epsilon)
    return { value, gradFunc }
  })
  return tf.tidy("FusedRMSNorm", () => f(x, scale)) // the name in profiles
}

// y = x · r · scale with r = (mean(x^2) + epsilon)^-1/2: dx = r · g - x · r^3 · mean(g · x) with g = dy · scale,
// dscale = sum(dy · x · r) over all positions
export function rmsNormGrads(dy: tf.Tensor, x: tf.Tensor, scale: tf.Tensor, epsilon: number) {
  return tf.tidy(() => {
    const r = x.square().mean(-1, true).add(epsilon).rsqrt()
    const g = dy.mul(scale)
    const dx = g.mul(r).sub(x.mul(r.pow(3)).mul(g.mul(x).mean(-1, true)))
    const dScale = dy.mul(x).mul(r).reshape([-1, scale.size]).sum(0).reshape(scale.shape)
    return [dx, dScale]
  })
}

// ---------------------------------------------------------------------------------------------------------------
// RoPE: x [B, T, N, H] · cos + rotate_half(x) · sin with the tables [positions, H] at the positions offset ..

class RopeProgram implements WebGPUProgram {
  variableNames = ["X", "C", "S"]
  outputShape: number[]
  shaderKey = "rope"
  dispatchLayout: { x: number[] }
  dispatch: Size3
  workgroupSize: Size3 = [64, 1, 1]
  size = true
  uniforms = "numTokens : i32, numHeads : i32, headDim : i32, offset : i32,"

  constructor(shape: number[]) {
    this.outputShape = shape
    this.dispatchLayout = { x: allDims(shape) }
    this.dispatch = webgpu_util.computeDispatch(this.dispatchLayout, shape, this.workgroupSize)
  }

  getUserCode() {
    return `
      fn main(index : i32) {
        if (index < uniforms.size) {
          let h = index % uniforms.headDim;
          let t = (index / (uniforms.headDim * uniforms.numHeads)) % uniforms.numTokens;
          // rotate_half: [-x2, x1]
          let half = uniforms.headDim / 2;
          let isSecond = h >= half;
          let partner = X[select(index + half, index - half, isSecond)];
          let rotated = select(-partner, partner, isSecond);
          let p = (uniforms.offset + t) * uniforms.headDim + h;
          result[index] = X[index] * C[p] + rotated * S[p];
        }
      }
    `
  }
}

export const canFuseRope = (x: tf.Tensor, cos: tf.Tensor) =>
  isWebGpu() &&
  x.rank === 4 &&
  x.dtype === "float32" &&
  cos.dtype === "float32" &&
  x.shape[3]! % 2 === 0

// x [B, T, N, H], cos and sin [positions, H]: tables from position 0 on
export function fusedRope(x: tf.Tensor, cos: tf.Tensor, sin: tf.Tensor, offset: number): tf.Tensor {
  const [, numTokens, numHeads, headDim] = x.shape as number[]
  const f = tf.customGrad((...args) => {
    const [input] = args as [tf.Tensor]
    const value = run(
      new RopeProgram(input.shape),
      [input, cos, sin],
      [
        { type: "int32", data: [numTokens] },
        { type: "int32", data: [numHeads] },
        { type: "int32", data: [headDim] },
        { type: "int32", data: [offset] },
      ],
    )
    const gradFunc = (dy: tf.Tensor) =>
      ropeGrad(dy, sliceTable(cos, offset, numTokens), sliceTable(sin, offset, numTokens))
    return { value, gradFunc }
  })
  return tf.tidy("FusedRoPE", () => f(x))
}

export const sliceTable = (table: tf.Tensor, offset: number, length: number) =>
  table.slice([offset, 0], [length, -1])

// RoPE is linear in x: dx = dy · cos + rotate_half^T(dy · sin), rotate_half^T(v) = [v2, -v1]. cos, sin: [T, H]
export function ropeGrad(dy: tf.Tensor, cos: tf.Tensor, sin: tf.Tensor) {
  return tf.tidy(() => {
    const [numPositions, headDim] = cos.shape
    const shape = [1, numPositions, 1, headDim]
    const [v1, v2] = tf.split(dy.mul(sin.reshape(shape)), 2, -1)
    return dy.mul(cos.reshape(shape)).add(tf.concat([v2, v1.neg()], -1))
  })
}
