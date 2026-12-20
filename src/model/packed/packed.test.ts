import { describe, expect, it } from "vitest"
import { packWeight, unpackWeight, type QuantizedWeight } from "./format"
import { canGatherRows, canMatMul, type PackedInfo } from "./packed"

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

  it("should pack words, then scale and bias of each group", () => {
    const packed = packWeight(weight)
    expect(packed).toHaveLength(32 + 8)
    expect(packed[31]).toBe(0x76543210)
    expect(Array.from(new Float32Array(packed.buffer, 4 * 32))).toEqual([1, 0, 2, 10, 3, 20, 4, 30])
  })

  it("should reject unexpected sizes", () => {
    expect(() => packWeight({ ...weight, cols: 64, rows: 4 })).toThrow("unexpected sizes")
    expect(() => packWeight({ ...weight, scales: new Float32Array(3) })).toThrow("unexpected sizes")
  })
})
