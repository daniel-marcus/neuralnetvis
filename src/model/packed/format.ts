// 4-bit weights as in MLX checkpoints ("affine", 4 bits, groups of 64), e.g. LiquidAI/LFM2.5-350M-MLX-4bit:
// weight = scale * value + bias, with the values 0..15 and a scale and a bias per group (64 consecutive weights of
// a row). Rows are the outputs of a torch Linear [out, in], or the tokens of an embedding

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

// the shaders read scale and bias of 2 groups at once: an even number of groups per row
export const isPackableSize = (cols: number) => cols > 0 && cols % (2 * GROUP_SIZE) === 0

// size of the packed buffer: 4 bits per weight, scale and bias (float32) per group
export const getPackedBytes = (numWeights: number) =>
  (4 * numWeights) / WEIGHTS_PER_WORD + (2 * 4 * numWeights) / GROUP_SIZE

// everything in one int32 buffer (a tensor has only one): the words of all rows, then [scale, bias] (float32 bits)
// of all groups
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
  const buffer = new ArrayBuffer(4 * (words.length + 2 * numGroups))
  new Uint32Array(buffer).set(words)
  const params = new Float32Array(buffer, 4 * words.length)
  for (let i = 0; i < numGroups; i++) {
    params[2 * i] = scales[i]
    params[2 * i + 1] = biases[i]
  }
  return new Int32Array(buffer)
}

// float32 values in the order of the model's weight, as the unpacking shader
export function unpackWeight({ words, scales, biases, rows, cols, transposed }: QuantizedWeight) {
  const out = new Float32Array(rows * cols)
  for (let i = 0; i < out.length; i++) {
    const value = (words[Math.floor(i / WEIGHTS_PER_WORD)] >>> (4 * (i % WEIGHTS_PER_WORD))) & 15
    const group = Math.floor(i / GROUP_SIZE)
    const [row, col] = [Math.floor(i / cols), i % cols]
    out[transposed ? col * rows + row : i] = value * scales[group] + biases[group]
  }
  return out
}
