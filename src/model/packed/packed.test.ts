import { describe, expect, it } from "vitest"
import {
  fromBfloat16Bits,
  getPackedBytes,
  packWeight,
  toBfloat16Bits,
  unpackWeight,
  type QuantizedWeight,
} from "./format"
import { assertFitsGpu, canGatherRows, canMatMul, type PackedInfo } from "./packed"
import lfm2 from "../../../public/models/lfm2.5-350m/model.json"
import lfm3 from "../../../public/models/lfm3-1.7b/model.json"

// the format and the conditions of the fast paths (the kernels need WebGPU, see scripts/webgpu-checks)

const info = (rows: number, cols: number, transposed: boolean): PackedInfo => ({
  rows,
  cols,
  transposed,
  numWords: 0,
  shape: transposed ? [cols, rows] : [rows, cols],
})

describe("canMatMul", () => {
  const dense = info(4608, 1024, true) // kernel [1024, 4608] from torch [4608, 1024]
  const embeddings = info(65536, 1024, false) // [vocab, hidden]

  it("should accept tokens times a Dense kernel", () => {
    expect(canMatMul([1, 1024], [1024, 4608], false, false, dense)).toBe(true)
    expect(canMatMul([7, 1024], [1024, 4608], false, false, dense)).toBe(true)
    expect(canMatMul([1, 7, 1024], [1, 1024, 4608], false, false, dense)).toBe(true)
  })

  it("should accept tokens times the transposed embeddings (logits)", () => {
    expect(canMatMul([3, 1024], [65536, 1024], false, true, embeddings)).toBe(true)
  })

  it("should reject products that don't reduce over the rows of the storage", () => {
    expect(canMatMul([1, 4608], [1024, 4608], false, true, dense)).toBe(false) // gradient: dy · kernel^T
    expect(canMatMul([1, 65536], [65536, 1024], false, false, embeddings)).toBe(false)
    expect(canMatMul([1024, 1], [1024, 4608], true, false, dense)).toBe(false)
  })

  it("should reject batched weights", () => {
    expect(canMatMul([2, 1, 1024], [2, 1024, 4608], false, false, dense)).toBe(false)
  })
})

describe("assertFitsGpu", () => {
  const getShapes = ({ weightsManifest }: typeof lfm3 | typeof lfm2) =>
    weightsManifest.flatMap((group) => group.weights.map((w) => w.shape))
  const getLimits = (bytes: number) => ({ maxStorageBufferBindingSize: bytes, maxBufferSize: 2e9 })
  const webGpuDefault = getLimits(128 * 1024 ** 2)

  it("should reject LFM3 with WebGPU's default limit, but not LFM2.5", () => {
    expect(() => assertFitsGpu(getShapes(lfm3), webGpuDefault)).toThrow("147 MB, the limit is 134")
    expect(() => assertFitsGpu(getShapes(lfm3), getLimits(2e9))).not.toThrow()
    expect(() => assertFitsGpu(getShapes(lfm2), webGpuDefault)).not.toThrow()
  })

  it("should use the size of the packed buffer", () => {
    const [rows, cols] = [2, 128]
    const [words, scales] = [new Uint32Array((rows * cols) / 8), new Float32Array(4)]
    const packed = packWeight({ words, scales, biases: scales, rows, cols, transposed: false })
    expect(getPackedBytes(rows * cols)).toBe(packed.byteLength)
  })
})

describe("canGatherRows", () => {
  it("should only accept rows of the storage", () => {
    const embeddings = info(65536, 1024, false)
    expect(canGatherRows([65536, 1024], 0, 0, embeddings)).toBe(true)
    expect(canGatherRows([65536, 1024], 1, 0, embeddings)).toBe(false)
    expect(canGatherRows([1024, 4608], 0, 0, info(4608, 1024, true))).toBe(false)
  })
})

describe("4-bit format", () => {
  const [rows, cols] = [2, 128]
  const weight: QuantizedWeight = {
    words: Uint32Array.from({ length: (rows * cols) / 8 }, () => 0x76543210), // values 0..7
    scales: Float32Array.of(1, 2, 3, 4),
    biases: Float32Array.of(0, 10, 20, 30),
    rows,
    cols,
    transposed: false,
  }

  it("should unpack the lowest bits first, with scale and bias per group", () => {
    const values = unpackWeight(weight)
    expect(Array.from(values.slice(0, 9))).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 0])
    expect(Array.from(values.slice(64, 67))).toEqual([10, 12, 14])
    expect(Array.from(values.slice(128, 131))).toEqual([20, 23, 26])
  })

  it("should unpack transposed weights", () => {
    const values = unpackWeight({ ...weight, transposed: true }) // [cols, rows]
    expect(Array.from(values.slice(0, 6))).toEqual([0, 20, 1, 23, 2, 26])
  })

  it("should pack words, then scale and bias of each group (bfloat16), up to a multiple of 4", () => {
    const packed = new Uint32Array(packWeight(weight).buffer)
    expect(packed).toHaveLength(32 + 4)
    expect(packed[31]).toBe(0x76543210)
    const pairs = Array.from(packed.slice(32), (w) => [w & 0xffff, w >>> 16].map(fromBfloat16Bits))
    expect(pairs).toEqual([
      [1, 0],
      [2, 10],
      [3, 20],
      [4, 30],
    ])
    const odd = { ...weight, rows: 3, words: new Uint32Array(48), scales: new Float32Array(6) }
    expect(packWeight({ ...odd, biases: odd.scales })).toHaveLength(48 + 6 + 2) // zeros
  })

  it("should keep bfloat16 values exactly, round others to the nearest one", () => {
    for (const value of [1, -0.0078125, 0.01171875, 2 ** -15, -65280, 2 ** 120]) {
      expect(fromBfloat16Bits(toBfloat16Bits(value))).toBe(value)
    }
    expect(fromBfloat16Bits(toBfloat16Bits(1 + 2 ** -9))).toBe(1) // halfway: to the even one
    expect(fromBfloat16Bits(toBfloat16Bits(1 + 3 * 2 ** -9))).toBe(1 + 2 ** -7)
    expect(fromBfloat16Bits(toBfloat16Bits(0.1))).toBeCloseTo(0.1, 3)
    const rounded = unpackWeight({ ...weight, scales: Float32Array.of(0.1, 1, 1, 1) })
    expect(rounded[1]).toBe(fromBfloat16Bits(toBfloat16Bits(0.1)))
  })

  it("should reject unexpected sizes", () => {
    expect(() => packWeight({ ...weight, cols: 64, rows: 4 })).toThrow("unexpected sizes")
    expect(() => packWeight({ ...weight, scales: new Float32Array(3) })).toThrow("unexpected sizes")
  })
})
