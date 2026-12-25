import type * as tf from "@tensorflow/tfjs"
import type { WebGPUBackend, WebGPUProgram } from "@tensorflow/tfjs-backend-webgpu"
import { webgpu_util } from "@tensorflow/tfjs-backend-webgpu"
import { GROUP_SIZE, WEIGHTS_PER_WORD } from "./format"
import { hasShaderF16 } from "./shader-f16"

// WebGPU programs for packed 4-bit weights (storage: see format.ts), run with the public runWebGPUProgram of the
// tfjs backend. The code uses tfjs' shader prelude: localIndex, workgroupId, numWorkgroups, uniforms, result,
// main(index) for flat dispatch layouts

export interface Storage {
  dataId: tf.DataId
  rows: number
  cols: number
  numWords: number
}

type Size3 = [number, number, number]
type Uniforms = { type: string; data: number[] }[]

const storageInfo = ({ dataId, numWords }: Storage): tf.TensorInfo => ({
  dataId,
  shape: [numWords],
  dtype: "int32",
})

const int32Uniforms = (...values: number[]): Uniforms =>
  values.map((value) => ({ type: "int32", data: [value] }))

const allDims = (shape: number[]) => shape.map((_, i) => i)

const WEIGHTS_PER_VEC4 = 4 * WEIGHTS_PER_WORD

// scale and bias (bfloat16) of a group from their word: the upper 16 bits of float32s
const BFLOAT16_SNIPPET = `
  fn getBfloat16Pair(word : u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(word << 16u), bitcast<f32>(word & 0xffff0000u));
  }
`

// 16 bytes of the storage at once: 32 weights, or scale and bias of 4 groups
const ROW_SNIPPET = `
  ${BFLOAT16_SNIPPET}
  // scale and bias of the group with the j-th vec4 of weights in the row
  fn getScaleBias(row : i32, j : i32) -> vec2<f32> {
    let group = row * uniforms.rowGroups + j / ${GROUP_SIZE / WEIGHTS_PER_VEC4};
    let words = bitcast<vec4<u32>>(W[uniforms.numRows * uniforms.rowVecs + group / 4]);
    return getBfloat16Pair(words[group % 4]);
  }
  // the 4-bit values 0, 2, 4, 6 and 1, 3, 5, 7 of a word (unorm: / 255)
  fn getEven(word : u32) -> vec4<f32> { return unpack4x8unorm(word & 0x0f0f0f0fu) * 255.0; }
  fn getOdd(word : u32) -> vec4<f32> { return unpack4x8unorm((word >> 4u) & 0x0f0f0f0fu) * 255.0; }
`
const ROW_UNIFORMS = "numRows : i32, rowVecs : i32, rowGroups : i32,"
const getRowUniforms = ({ rows, cols }: Storage) => [
  rows,
  cols / WEIGHTS_PER_VEC4,
  cols / GROUP_SIZE,
]

// threadsPerRow threads stride over a row together, each of them computes rowsPerThread rows at once (the inputs
// are read once for all of them), threads: per workgroup
export interface MatVecConfig {
  threadsPerRow: number
  rowsPerThread: number
  threads: number
}

// TODO: verify on M2, where 8, 1, 128 was the fastest in `pnpm test:webgpu matvec-sweep` (random weights):
// pnpm test:webgpu chat 8/1/128 8/2/128 8/4/128
export const MATVEC_CONFIG: MatVecConfig = { threadsPerRow: 8, rowsPerThread: 4, threads: 128 }

// adds the products of row r with the inputs of the vec4 j of weights (see MatVecProgram) to its sum
const dotRow = (r: number) => `
          {
            let words = bitcast<vec4<u32>>(W[row${r} * uniforms.rowVecs + j]);
            let scaleBias = getScaleBias(row${r}, j);
            let weighted = dot(getEven(words.x), even0) + dot(getOdd(words.x), odd0)
              + dot(getEven(words.y), even1) + dot(getOdd(words.y), odd1)
              + dot(getEven(words.z), even2) + dot(getOdd(words.z), odd2)
              + dot(getEven(words.w), even3) + dot(getOdd(words.w), odd3);
            sum${r} = sum${r} + scaleBias.x * weighted + scaleBias.y * total;
          }`

// one token: x [1, cols] · storage^T -> [rows]. Each weight is read once: several threads per output stride over
// the row, then their sums are added in workgroup memory
export class MatVecProgram implements WebGPUProgram {
  variableNames = ["X", "W"]
  variableComponents = [4, 4]
  outputShape: number[]
  shaderKey: string
  dispatchLayout: { x: number[] }
  dispatch: Size3
  workgroupSize: Size3
  uniforms = ROW_UNIFORMS

  constructor(
    outputShape: number[],
    numRows: number,
    private config: MatVecConfig = MATVEC_CONFIG,
  ) {
    const { threadsPerRow, rowsPerThread, threads } = config
    this.outputShape = outputShape // [..., numRows], leading dims 1
    this.dispatchLayout = { x: allDims(outputShape) }
    this.workgroupSize = [threads, 1, 1]
    const rowsPerWorkgroup = (threads / threadsPerRow) * rowsPerThread
    this.dispatch = [Math.ceil(numRows / rowsPerWorkgroup), 1, 1]
    this.shaderKey = `q4MatVec_${threadsPerRow}_${rowsPerThread}_${threads}`
  }

  getUserCode() {
    const { threadsPerRow: t, rowsPerThread: m, threads } = this.config
    const rowsPerWorkgroup = (threads / t) * m
    const each = (f: (i: number) => string) => Array.from({ length: m }, (_, i) => f(i)).join("\n")
    // the inputs of the 4 words of a vec4 of weights, as the even and odd 4-bit values
    const xs = [0, 1, 2, 3]
      .map(
        (i) => `
          let a${i} = X[8 * j + ${2 * i}];
          let b${i} = X[8 * j + ${2 * i + 1}];
          let even${i} = vec4<f32>(a${i}.xz, b${i}.xz);
          let odd${i} = vec4<f32>(a${i}.yw, b${i}.yw);`,
      )
      .join("")
    return `
      ${ROW_SNIPPET}
      var<workgroup> partial : array<f32, ${threads * m}>; // [row of the workgroup, lane]
      fn main(index : i32) {
        // flat workgroup index: tfjs spreads large dispatches over x, y and z
        let wg = i32(workgroupId.z * numWorkgroups.x * numWorkgroups.y + workgroupId.y * numWorkgroups.x + workgroupId.x);
        let lane = i32(localIndex) % ${t};
        let firstRow = (i32(localIndex) / ${t}) * ${m}; // of the workgroup
        let wgRow = wg * ${rowsPerWorkgroup};
        // no early return: barrier below
        ${each(
          (r) => `let row${r} = min(wgRow + firstRow + ${r}, uniforms.numRows - 1);
        var sum${r} = 0.0;`,
        )}
        for (var j = lane; j < uniforms.rowVecs; j = j + ${t}) {
          ${xs}
          let total = dot(a0 + b0 + a1 + b1 + a2 + b2 + a3 + b3, vec4<f32>(1.0));
          ${each(dotRow)}
        }
        ${each((r) => `partial[(firstRow + ${r}) * ${t} + lane] = sum${r};`)}
        workgroupBarrier();
        // the rows of the workgroup, each by one thread
        for (var r = i32(localIndex); r < ${rowsPerWorkgroup}; r = r + ${threads}) {
          var sum = 0.0;
          for (var l = 0; l < ${t}; l = l + 1) {
            sum = sum + partial[r * ${t} + l];
          }
          let outRow = wgRow + r;
          if (outRow < uniforms.numRows) {
            result[outRow] = sum;
          }
        }
      }
    `
  }
}

const TILE = 32 // tokens, rows and columns
const THREADS = 8 // in both directions: 4 tokens and 4 rows per thread

// several tokens: x [numTokens, cols] · storage^T -> [numTokens, rows]. Each workgroup computes a tile of the output
// and goes over the columns in steps of 32: the inputs and the unpacked weights of the step are loaded into
// workgroup memory once, then shared by all threads (as tfjs' float32 matMul)
class MatMulProgram implements WebGPUProgram {
  variableNames = ["X", "W"]
  variableComponents = [4, 4]
  outputShape: number[]
  shaderKey = "q4MatMul"
  dispatchLayout: { x: number[] }
  dispatch: Size3
  workgroupSize: Size3 = [THREADS * THREADS, 1, 1]
  uniforms = `${ROW_UNIFORMS} numTokens : i32,`

  constructor(outputShape: number[], numRows: number, numTokens: number) {
    this.outputShape = outputShape // [..., numRows]
    this.dispatchLayout = { x: allDims(outputShape) }
    this.dispatch = [Math.ceil(numRows / TILE) * Math.ceil(numTokens / TILE), 1, 1]
  }

  getUserCode() {
    const vecs = TILE / 4 // vec4s per token or row of a tile
    const perThread = (TILE * vecs) / THREADS ** 2
    return `
      ${ROW_SNIPPET}
      var<workgroup> xTile : array<vec4<f32>, ${TILE * vecs}>; // [token, column / 4]
      var<workgroup> wTile : array<vec4<f32>, ${TILE * vecs}>; // [row, column / 4]
      fn main(index : i32) {
        let wg = i32(workgroupId.z * numWorkgroups.x * numWorkgroups.y + workgroupId.y * numWorkgroups.x + workgroupId.x);
        let local = i32(localIndex);
        let tokenTiles = (uniforms.numTokens + ${TILE - 1}) / ${TILE};
        let tileToken = (wg % tokenTiles) * ${TILE};
        let tileRow = (wg / tokenTiles) * ${TILE};
        let threadToken = (local / ${THREADS}) * 4;
        let threadRow = (local % ${THREADS}) * 4;
        var sums = array<vec4<f32>, 4>(); // [token][row]
        for (var j = 0; j < uniforms.rowVecs; j = j + 1) {
          for (var i = local * ${perThread}; i < (local + 1) * ${perThread}; i = i + 1) {
            // after the end: the last token again, not written
            let token = min(tileToken + i / ${vecs}, uniforms.numTokens - 1);
            xTile[i] = X[(token * uniforms.rowVecs + j) * ${vecs} + i % ${vecs}];
          }
          for (var i = local * ${perThread}; i < (local + 1) * ${perThread}; i = i + 2) {
            let row = min(tileRow + i / ${vecs}, uniforms.numRows - 1);
            let word = bitcast<vec4<u32>>(W[row * uniforms.rowVecs + j])[(i % ${vecs}) / 2];
            let scaleBias = getScaleBias(row, j);
            let even = getEven(word) * scaleBias.x + scaleBias.y;
            let odd = getOdd(word) * scaleBias.x + scaleBias.y;
            wTile[i] = vec4<f32>(even.x, odd.x, even.y, odd.y);
            wTile[i + 1] = vec4<f32>(even.z, odd.z, even.w, odd.w);
          }
          workgroupBarrier();
          for (var k = 0; k < ${vecs}; k = k + 1) {
            let w = mat4x4<f32>(
              wTile[threadRow * ${vecs} + k],
              wTile[(threadRow + 1) * ${vecs} + k],
              wTile[(threadRow + 2) * ${vecs} + k],
              wTile[(threadRow + 3) * ${vecs} + k]);
            for (var t = 0; t < 4; t = t + 1) {
              sums[t] = sums[t] + xTile[(threadToken + t) * ${vecs} + k] * w; // a dot product per row
            }
          }
          workgroupBarrier();
        }
        for (var t = 0; t < 4; t = t + 1) {
          let token = tileToken + threadToken + t;
          for (var r = 0; r < 4; r = r + 1) {
            let row = tileRow + threadRow + r;
            if (token < uniforms.numTokens && row < uniforms.numRows) {
              result[token * uniforms.numRows + row] = sums[t][r];
            }
          }
        }
      }
    `
  }
}

export const MATMUL_CONFIG = { useF16: true } // if the GPU has it, false: for benchmarks

const F16_TOKENS = 32 // tile
const F16_ROWS = 64
const COLS = 32 // per step
const BLOCKS = COLS / 4 // of 4 columns

const four = (f: (i: number) => string) => [0, 1, 2, 3].map(f)

// As MatMulProgram, but the tiles in workgroup memory have 16-bit floats: its bandwidth is the limit, not the
// arithmetic (M4: 1.6 -> 2.5 TFLOPS). As 4x4 matrices, for fewer accesses (the browser adds a bounds check to each).
// The sums are 32-bit, only those of a step (32 products) are 16-bit
class MatMulF16Program implements WebGPUProgram {
  variableNames = ["X", "W"]
  variableComponents = [4, 4]
  outputShape: number[]
  shaderKey = "q4MatMulF16"
  dispatchLayout: { x: number[] }
  dispatch: Size3
  workgroupSize: Size3 = [(F16_TOKENS / 4) * (F16_ROWS / 4), 1, 1] // 4 tokens and 4 rows per thread
  uniforms = `${ROW_UNIFORMS} numTokens : i32,`

  constructor(outputShape: number[], numRows: number, numTokens: number) {
    this.outputShape = outputShape // [..., numRows]
    this.dispatchLayout = { x: allDims(outputShape) }
    this.dispatch = [Math.ceil(numRows / F16_ROWS) * Math.ceil(numTokens / F16_TOKENS), 1, 1]
  }

  getUserCode() {
    const [threads] = this.workgroupSize
    return `
      ${ROW_SNIPPET}
      var<workgroup> xTile : array<mat4x4<f16>, ${(F16_TOKENS / 4) * BLOCKS}>; // [token / 4, column / 4]: [token][column]
      var<workgroup> wTile : array<mat4x4<f16>, ${(F16_ROWS / 4) * BLOCKS}>; // [row / 4, column / 4]: [column][row]
      // after the end: the last token again, not written. Clamped to the range of f16
      fn getInputs(token : i32, col : i32) -> vec4<f16> {
        let x = X[min(token, uniforms.numTokens - 1) * uniforms.rowVecs * ${BLOCKS} + col];
        return vec4<f16>(clamp(x, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
      }
      fn main(index : i32) {
        let wg = i32(workgroupId.z * numWorkgroups.x * numWorkgroups.y + workgroupId.y * numWorkgroups.x + workgroupId.x);
        let local = i32(localIndex);
        let tokenTiles = (uniforms.numTokens + ${F16_TOKENS - 1}) / ${F16_TOKENS};
        let tileToken = (wg % tokenTiles) * ${F16_TOKENS};
        let tileRow = (wg / tokenTiles) * ${F16_ROWS};
        let tokenBlock = local / ${F16_ROWS / 4};
        let rowBlock = local % ${F16_ROWS / 4};
        var sums = mat4x4<f32>(); // [token][row]
        for (var j = 0; j < uniforms.rowVecs; j = j + 1) {
          for (var i = local; i < ${(F16_TOKENS / 4) * BLOCKS}; i = i + ${threads}) {
            let token = tileToken + 4 * (i / ${BLOCKS});
            let col = j * ${BLOCKS} + i % ${BLOCKS};
            xTile[i] = mat4x4<f16>(${four((t) => `getInputs(token + ${t}, col)`).join(", ")});
          }
          // a word (8 weights) of 4 rows
          for (var i = local; i < ${(F16_ROWS / 4) * (BLOCKS / 2)}; i = i + ${threads}) {
            let firstRow = tileRow + 4 * (i / ${BLOCKS / 2});
            ${four(
              (r) => `
            let row${r} = min(firstRow + ${r}, uniforms.numRows - 1);
            let word${r} = bitcast<vec4<u32>>(W[row${r} * uniforms.rowVecs + j])[i % ${BLOCKS / 2}];
            let scaleBias${r} = getScaleBias(row${r}, j);
            let even${r} = vec4<f16>(getEven(word${r}) * scaleBias${r}.x + scaleBias${r}.y);
            let odd${r} = vec4<f16>(getOdd(word${r}) * scaleBias${r}.x + scaleBias${r}.y);`,
            ).join("")}
            let even = transpose(mat4x4<f16>(even0, even1, even2, even3));
            let odd = transpose(mat4x4<f16>(odd0, odd1, odd2, odd3));
            wTile[2 * i] = mat4x4<f16>(even[0], odd[0], even[1], odd[1]);
            wTile[2 * i + 1] = mat4x4<f16>(even[2], odd[2], even[3], odd[3]);
          }
          workgroupBarrier();
          var stepSums = mat4x4<f16>();
          for (var k = 0; k < ${BLOCKS}; k = k + 1) {
            stepSums = stepSums + wTile[rowBlock * ${BLOCKS} + k] * xTile[tokenBlock * ${BLOCKS} + k];
          }
          sums = sums + mat4x4<f32>(${four((t) => `vec4<f32>(stepSums[${t}])`).join(", ")});
          workgroupBarrier();
        }
        for (var t = 0; t < 4; t = t + 1) {
          let token = tileToken + 4 * tokenBlock + t;
          for (var r = 0; r < 4; r = r + 1) {
            let row = tileRow + 4 * rowBlock + r;
            if (token < uniforms.numTokens && row < uniforms.numRows) {
              result[token * uniforms.numRows + row] = sums[t][r];
            }
          }
        }
      }
    `
  }
}

// x: float32 [..., cols] with numTokens rows -> float32 outputShape [..., rows]
// matVecConfig: for one token (benchmarks)
export function runMatMul(
  backend: WebGPUBackend,
  x: tf.TensorInfo,
  storage: Storage,
  numTokens: number,
  outputShape: number[],
  matVecConfig?: MatVecConfig,
) {
  const inputs = [x, storageInfo(storage)]
  const rowUniforms = getRowUniforms(storage)
  if (numTokens === 1) {
    const program = new MatVecProgram(outputShape, storage.rows, matVecConfig)
    return backend.runWebGPUProgram(program, inputs, "float32", int32Uniforms(...rowUniforms))
  }
  const useF16 = MATMUL_CONFIG.useF16 && hasShaderF16(backend.device)
  const Program = useF16 ? MatMulF16Program : MatMulProgram
  const program = new Program(outputShape, storage.rows, numTokens)
  const uniforms = int32Uniforms(...rowUniforms, numTokens)
  return backend.runWebGPUProgram(program, inputs, "float32", uniforms)
}

// a program that computes each output value from a single weight
abstract class ValueProgram implements WebGPUProgram {
  abstract variableNames: string[]
  abstract shaderKey: string
  outputShape: number[]
  dispatchLayout: { x: number[] }
  dispatch: Size3
  workgroupSize: Size3 = [64, 1, 1]
  size = true
  uniforms = "rows : i32, cols : i32,"

  constructor(outputShape: number[]) {
    this.outputShape = outputShape
    this.dispatchLayout = { x: allDims(outputShape) }
    this.dispatch = webgpu_util.computeDispatch(
      this.dispatchLayout,
      outputShape,
      this.workgroupSize,
    )
  }

  abstract getRowCol(): string // defines r and c for the output index

  getUserCode() {
    return `
      ${BFLOAT16_SNIPPET}
      fn main(index : i32) {
        if (index < uniforms.size) {
          ${this.getRowCol()}
          let i = r * uniforms.cols + c;
          let value = (bitcast<u32>(W[i / ${WEIGHTS_PER_WORD}]) >> (4u * u32(i % ${WEIGHTS_PER_WORD}))) & 15u;
          let params = getBfloat16Pair(bitcast<u32>(W[uniforms.rows * uniforms.cols / ${WEIGHTS_PER_WORD} + i / ${GROUP_SIZE}]));
          result[index] = f32(value) * params.x + params.y;
        }
      }
    `
  }
}

class UnpackProgram extends ValueProgram {
  variableNames = ["W"]
  shaderKey: string

  constructor(
    outputShape: number[],
    private transposed: boolean,
  ) {
    super(outputShape)
    this.shaderKey = `q4Unpack_${transposed}`
  }

  getRowCol() {
    return this.transposed
      ? "let r = index % uniforms.rows; let c = index / uniforms.rows;"
      : "let r = index / uniforms.cols; let c = index % uniforms.cols;"
  }
}

// the logical float32 values (row-major): the storage [rows, cols] or, transposed, [cols, rows]
// outputShape: any shape with rows * cols values
export function runUnpack(
  backend: WebGPUBackend,
  storage: Storage,
  transposed: boolean,
  outputShape: number[],
) {
  const program = new UnpackProgram(outputShape, transposed)
  const uniforms = int32Uniforms(storage.rows, storage.cols)
  return backend.runWebGPUProgram(program, [storageInfo(storage)], "float32", uniforms)
}

class GatherRowsProgram extends ValueProgram {
  variableNames = ["I", "W"]
  shaderKey = "q4GatherRows"

  getRowCol() {
    return `
      let r = clamp(I[index / uniforms.cols], 0, uniforms.rows - 1);
      let c = index % uniforms.cols;
    `
  }
}

// rows of the storage (embedding lookup): indices [...] -> [..., cols]
export function runGatherRows(backend: WebGPUBackend, indices: tf.TensorInfo, storage: Storage) {
  const program = new GatherRowsProgram([...indices.shape, storage.cols])
  const uniforms = int32Uniforms(storage.rows, storage.cols)
  return backend.runWebGPUProgram(program, [indices, storageInfo(storage)], "float32", uniforms)
}
