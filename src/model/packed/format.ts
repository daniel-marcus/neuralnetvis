// 4-bit weights as in MLX checkpoints ("affine", 4 bits, groups of 64), e.g. LiquidAI/LFM2.5-350M-MLX-4bit:
// weight = scale * value + bias, with the values 0..15 and a scale and a bias per group (64 consecutive weights of
// a row). Rows are the outputs of a torch Linear [out, in], or the tokens of an embedding. Scales and biases are
// stored as bfloat16 (as in the checkpoints)

export const WEIGHTS_PER_WORD = 8 // 4 bits each, the first one in the lowest bits
export const GROUP_SIZE = 64

export interface QuantizedWeight {
  words: Uint32Array // the values [rows, cols / 8]
  scales: Float32Array // [rows, cols / 64]
  biases: Float32Array // [rows, cols / 64]
  rows: number
  cols: number
  transposed: boolean // the weight is the transposed [cols, rows], e.g. a Dense kernel from a torch Linear
}

// an even number of groups per row (as the checkpoints, and checked so)
export const isPackableSize = (cols: number) => cols > 0 && cols % (2 * GROUP_SIZE) === 0

// int32 values of the packed buffer: 4 bits per weight, scale and bias of a group (bfloat16 each) in one, a multiple
// of 4 (the shaders read vec4s)
const getPackedWords = (numWeights: number) =>
  Math.ceil((numWeights / WEIGHTS_PER_WORD + numWeights / GROUP_SIZE) / 4) * 4

// 0.5625 bytes per weight (with float32 scales and biases: 0.625)
export const getPackedBytes = (numWeights: number) => 4 * getPackedWords(numWeights)

// bfloat16: the upper 16 bits of a float32, rounded to the nearest even. MLX checkpoints have bfloat16 scales and
// biases: exact
const f32 = new Float32Array(1)
const u32 = new Uint32Array(f32.buffer)
export function toBfloat16Bits(value: number) {
  f32[0] = value
  const bits = u32[0]
  if (Number.isNaN(value)) return 0x7fc0
  return ((bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16) & 0xffff
}
export function fromBfloat16Bits(bits: number) {
  u32[0] = bits << 16
  return f32[0]
}
const roundToBfloat16 = (value: number) => fromBfloat16Bits(toBfloat16Bits(value))

// everything in one int32 buffer (a tensor has only one): the words of all rows, then one per group with the scale
// in the lower and the bias in the upper 16 bits (bfloat16), zeros up to a multiple of 4
export function packWeight({ words, scales, biases, rows, cols }: QuantizedWeight) {
  const numGroups = (rows * cols) / GROUP_SIZE
  if (
    !isPackableSize(cols) ||
    words.length * WEIGHTS_PER_WORD !== rows * cols ||
    scales.length !== numGroups ||
    biases.length !== numGroups
  ) {
    const lengths = [words, scales, biases].map((a) => a.length).join(", ")
    throw new Error(`4-bit weight [${rows}, ${cols}]: unexpected sizes ${lengths}`)
  }
  const packed = new Uint32Array(getPackedWords(rows * cols))
  packed.set(words)
  for (let i = 0; i < numGroups; i++) {
    packed[words.length + i] = toBfloat16Bits(scales[i]) | (toBfloat16Bits(biases[i]) << 16)
  }
  return new Int32Array(packed.buffer)
}

// float32 values in the order of the model's weight, as the unpacking shader (scales and biases as bfloat16)
export function unpackWeight({ words, scales, biases, rows, cols, transposed }: QuantizedWeight) {
  const out = new Float32Array(rows * cols)
  const [groupScales, groupBiases] = [scales.map(roundToBfloat16), biases.map(roundToBfloat16)]
  for (let i = 0; i < out.length; i++) {
    const value = (words[Math.floor(i / WEIGHTS_PER_WORD)] >>> (4 * (i % WEIGHTS_PER_WORD))) & 15
    const group = Math.floor(i / GROUP_SIZE)
    const [row, col] = [Math.floor(i / cols), i % cols]
    out[transposed ? col * rows + row : i] = value * groupScales[group] + groupBiases[group]
  }
  return out
}
