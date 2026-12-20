import {
  GROUP_SIZE,
  unpackWeight,
  WEIGHTS_PER_WORD,
  type QuantizedWeight,
} from "@/model/packed/format"
import type { SafeTensors, SafetensorsMapper } from "."

// LFM2 checkpoint (e.g. https://huggingface.co/LiquidAI/LFM2.5-350M-MLX-4bit) -> model.json of ml-notebooks/lfm2.py.
// Same mapping as load_lfm2_weights there, keep both in sync!
// By the names of the layers (block_{i}_{part}), not by their order:
// - torch Linear weights [out, in] -> Dense kernels [in, out]: transposed
// - conv.in_proj [3 * hidden, in] = B, C, x stacked -> 3 Dense layers (conv_b, conv_c, conv_x)
// - conv.conv [hidden, 1, kernelSize] (MLX: [hidden, kernelSize, 1]) -> DepthwiseConv1D kernel [kernelSize, hidden, 1]
// - q/k/v_proj [heads * headDim, in] -> [in, heads, headDim], out_proj [out, heads * headDim] -> [heads, headDim,
//   out]: transposed (RotaryGroupQueryAttention)
// - model.embedding_norm is the final norm (after the last block, despite its name)
// LFM3 (e.g. https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit, model.json: scripts/lfm-model-json.mts): the same
// with a gate per attention head, norms after the operator and the MLP, and some other names (LFM3_NAMES)
// 4-bit checkpoints (MLX): the Linear weights and the embeddings as they are in the file ({name}.weight, .scales and
// .biases), the transposes above are then part of the weight (QuantizedWeight.transposed)
export const mapLfm2: SafetensorsMapper = {
  map(tensors, weightSpecs) {
    return weightSpecs.map(({ name }) => {
      const quantized = getQuantizedWeight(tensors, name)
      return quantized ? unpackWeight(quantized) : getWeight(tensors, name)
    })
  },
  mapQuantized: (tensors, name) => getQuantizedWeight(tensors, name) ?? getWeight(tensors, name),
}

// block parts of the Keras model -> [tensor name in the block (model.layers.{i}.), conversion]
const BLOCK_WEIGHTS: Record<string, [string, Conversion]> = {
  "operator_norm/scale": ["operator_norm.weight", "none"],
  "conv_b/kernel": ["conv.in_proj.weight", "inProjB"],
  "conv_c/kernel": ["conv.in_proj.weight", "inProjC"],
  "conv_x/kernel": ["conv.in_proj.weight", "inProjX"],
  "conv/depthwise_kernel": ["conv.conv.weight", "transpose"], // [hidden, 1, k] -> [k, hidden, 1]
  "conv_out/kernel": ["conv.out_proj.weight", "transpose"],
  "attention/query/kernel": ["self_attn.q_proj.weight", "transpose"],
  "attention/key/kernel": ["self_attn.k_proj.weight", "transpose"],
  "attention/value/kernel": ["self_attn.v_proj.weight", "transpose"],
  "attention/attention_output/kernel": ["self_attn.out_proj.weight", "transpose"],
  "attention/query_norm/scale": ["self_attn.q_layernorm.weight", "none"],
  "attention/key_norm/scale": ["self_attn.k_layernorm.weight", "none"],
  "attention/gate/kernel": ["self_attn.gate_proj.weight", "transpose"], // LFM3
  "post_operator_norm/scale": ["post_operator_norm.weight", "none"], // LFM3
  "post_ffn_norm/scale": ["post_ffn_norm.weight", "none"], // LFM3
  "ffn_norm/scale": ["ffn_norm.weight", "none"],
  "ffn_gate/kernel": ["feed_forward.w1.weight", "transpose"],
  "ffn_up/kernel": ["feed_forward.w3.weight", "transpose"],
  "ffn_down/kernel": ["feed_forward.w2.weight", "transpose"],
}

const OTHER_WEIGHTS: Record<string, string> = {
  "token_embedding/embeddings": "embed_tokens.weight", // [vocab, hidden] as in Keras
  "final_norm/scale": "embedding_norm.weight",
}

// LFM2 -> LFM3
const LFM3_NAMES: Record<string, string> = {
  "self_attn.out_proj": "self_attn.o_proj",
  "self_attn.q_layernorm": "self_attn.q_norm",
  "self_attn.k_layernorm": "self_attn.k_norm",
}
const toLfm3Name = (name: string) =>
  name.replace(/self_attn\.\w+/, (part) => LFM3_NAMES[part] ?? part)

// Hugging Face, MLX checkpoints of LFM3, base model only
const PREFIXES = ["model.", "language_model.model.", ""]

type Conversion = "none" | "transpose" | "inProjB" | "inProjC" | "inProjX"
const IN_PROJ_PARTS: Conversion[] = ["inProjB", "inProjC", "inProjX"]

function getWeight(tensors: SafeTensors, specName: string) {
  const [tensorName, conversion] = findTensor(specName)
  const { data, shape } = getTensor(tensors, tensorName)
  const [rows, cols] = [shape[0], data.length / shape[0]] // [out, in] (conv: [hidden, k])
  if (conversion === "none") return data
  if (conversion === "transpose") return transposeRows(data, cols, 0, rows)
  const part3 = rows / 3 // in_proj: B, C, x
  return transposeRows(data, cols, IN_PROJ_PARTS.indexOf(conversion) * part3, part3)
}

// tensor name (LFM2, without prefix) and conversion
function findTensor(specName: string): [string, Conversion] {
  const other = OTHER_WEIGHTS[specName]
  if (other) return [other, "none"]
  const [, block, part] = /^block_(\d+)_(.+)$/.exec(specName) ?? []
  const [tensorName, conversion] = BLOCK_WEIGHTS[part] ?? []
  if (!tensorName) throw new Error(`LFM2: unknown weight ${specName}`)
  return [`layers.${block}.${tensorName}`, conversion]
}

// undefined if the tensor is not quantized (norms, depthwise convolutions)
function getQuantizedWeight(tensors: SafeTensors, specName: string): QuantizedWeight | undefined {
  const [tensorName, conversion] = findTensor(specName)
  const { words, shape } = getTensor(tensors, tensorName)
  if (!words) return undefined
  const getParams = (name: string) => getTensor(tensors, tensorName.replace(/weight$/, name)).data
  const cols = shape[1] * WEIGHTS_PER_WORD
  const part = IN_PROJ_PARTS.indexOf(conversion) // in_proj: B, C, x
  const rows = part < 0 ? shape[0] : shape[0] / 3
  const start = Math.max(part, 0) * rows
  const getRows = <T extends Uint32Array | Float32Array>(data: T, perRow: number) =>
    data.subarray(start * perRow, (start + rows) * perRow) as T
  return {
    words: getRows(words, shape[1]),
    scales: getRows(getParams("scales"), cols / GROUP_SIZE),
    biases: getRows(getParams("biases"), cols / GROUP_SIZE),
    rows,
    cols,
    transposed: conversion !== "none",
  }
}

function getTensor(tensors: SafeTensors, name: string) {
  for (const prefix of PREFIXES) {
    const tensor = tensors[prefix + name] ?? tensors[prefix + toLfm3Name(name)]
    if (tensor) return tensor
  }
  throw new Error(`Missing tensor model.${name}`)
}

// rows start .. start + numRows of data [rows, cols], transposed: [cols, numRows]
export function transposeRows(data: Float32Array, cols: number, start: number, numRows: number) {
  const out = new Float32Array(cols * numRows)
  for (let r = 0; r < numRows; r++) {
    const row = data.subarray((start + r) * cols, (start + r + 1) * cols)
    for (let c = 0; c < cols; c++) out[c * numRows + r] = row[c]
  }
  return out
}
