import type { SafetensorsMapperName } from "@/model/safetensors"

export interface ModelDef {
  key: string
  name?: string // official name, e.g. for external models
  path: string
  version: string
  sourceUrl?: string
  lazyLoadWeights?: boolean
  // too large for the previews in the tiles: weights and tokenizer are loaded only while the scene is open (even if they
  // are cached) and freed when it is closed
  unloadOnClose?: boolean
  isShared?: boolean // also used by the chat: scene and chat use the same instance, see shared-model.ts
  // weights from a safetensors file (e.g. Hugging Face) instead of the weight files in model.json
  // is4Bit: MLX checkpoint with 4-bit weights, they stay 4-bit on the GPU with WebGPU, see model/packed
  // needsWebGPU: too large for the float32 fallback of 4-bit weights
  safetensors?: {
    url: string
    mapper: SafetensorsMapperName
    is4Bit?: boolean
    needsWebGPU?: boolean
  }
  tokenizerUrl?: string // tokenizer.json on Hugging Face, default: next to model.json
  // dsKey?: string
}

const defineModels = <T extends Record<string, ModelDef>>(models: T) => models
const models = defineModels({
  "cifar-10": {
    key: "cifar-10",
    path: "/models/cifar-10/model.json",
    version: "1.0",
  },
  "cifar-100": {
    key: "cifar-100",
    path: "/models/cifar-100/model.json",
    version: "1.0",
  },
  mnist: {
    key: "mnist",
    path: "/models/mnist-conv/model.json",
    version: "1.0",
  },
  "fashion-mnist": {
    key: "fashion-mnist",
    path: "/models/fashion-mnist/model.json",
    version: "1.0",
  },
  "california-housing": {
    key: "california-housing",
    path: "/models/california-housing/model.json",
    version: "1.0",
  },
  "auto-mpg": {
    key: "auto-mpg",
    path: "/models/auto-mpg/model.json",
    version: "1.0",
  },
  "hand-pose": {
    key: "hand-pose",
    path: "/models/hand-pose/model.json",
    version: "1.0",
  },
  "mobilenet-v2-96": {
    key: "mobilenet-v2-96",
    path: "/models/mobilenet-v2/mobilenetv2_1.00_96.json",
    version: "1.0",
    sourceUrl: "https://keras.io/api/applications/mobilenet/#mobilenetv2-function",
    lazyLoadWeights: true,
  },
  /* "mobilenet-v2-128": {
    key: "mobilenet-v2-128",
    path: "/models/mobilenet-v2/mobilenetv2_1.00_128.json",
    version: "1.0",
    sourceUrl:
      "https://keras.io/api/applications/mobilenet/#mobilenetv2-function",
    lazyLoadWeights: true,
  }, */
  "mobilenet-v2-224": {
    key: "mobilenet-v2-224",
    path: "/models/mobilenet-v2/mobilenetv2_1.00_224.json",
    version: "1.0",
    sourceUrl: "https://keras.io/api/applications/mobilenet/#mobilenetv2-function",
    lazyLoadWeights: true,
  },
  imdb: {
    key: "imdb",
    path: "/models/imdb/transformer/model.json",
    version: "1.1",
  },
  quickdraw: {
    key: "quickdraw",
    path: "/models/quickdraw/model.json",
    version: "1.0",
  },
  tweets: {
    key: "tweets",
    path: "/models/tweets/model.json",
    version: "0.3",
  },
  tinystories: {
    key: "tinystories",
    name: "TinyStories-3M",
    path: "/models/tinystories/model.json",
    version: "2.0", // TinyStories-3M (1.0: TinyStories-1M)
    sourceUrl: "https://huggingface.co/roneneldan/TinyStories-3M",
    lazyLoadWeights: true,
    isShared: true,
  },
  gpt2: {
    key: "gpt2",
    name: "GPT-2",
    path: "/models/gpt2/model.json", // see ml-notebooks/gpt2.py
    version: "2.0", // 1.0: weights in the repo, <|endoftext|> = 0
    sourceUrl: "https://huggingface.co/openai-community/gpt2",
    lazyLoadWeights: true,
    isShared: true,
    safetensors: {
      url: "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors",
      mapper: "gpt2",
    },
  },
  "lfm2.5-350m": {
    key: "lfm2.5-350m",
    name: "LFM2.5-350M",
    path: "/models/lfm2.5-350m/model.json", // see ml-notebooks/lfm2.py
    version: "2.0", // 4-bit (1.0: BF16)
    sourceUrl: "https://huggingface.co/LiquidAI/LFM2.5-350M-MLX-4bit",
    lazyLoadWeights: true,
    isShared: true,
    safetensors: {
      url: "https://huggingface.co/LiquidAI/LFM2.5-350M-MLX-4bit/resolve/f6cb4e006bb7a2d8a6afa14ec0a53e0586f65a5b/model.safetensors",
      mapper: "lfm2",
      is4Bit: true,
    },
  },
  "lfm3-1.7b": {
    key: "lfm3-1.7b",
    name: "LFM3-1.7B",
    path: "/models/lfm3-1.7b/model.json", // see scripts/lfm-model-json.mts
    version: "1.0",
    sourceUrl: "https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit",
    lazyLoadWeights: true,
    unloadOnClose: true,
    isShared: true,
    safetensors: {
      url: "https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit/resolve/91f34088d6946482cbcae11b85d4657093618c34/model.safetensors",
      mapper: "lfm2",
      is4Bit: true,
      needsWebGPU: true, // 7 GB as float32
    },
    tokenizerUrl:
      "https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit/resolve/91f34088d6946482cbcae11b85d4657093618c34/tokenizer.json",
  },
})

export type ModelKey = keyof typeof models

export function getModelDef(modelKey: ModelKey): ModelDef | undefined {
  return models[modelKey]
}

export const getExternalUrls = ({ safetensors, tokenizerUrl }: ModelDef) =>
  [safetensors?.url, tokenizerUrl].filter((url) => url !== undefined)

export const getAllExternalUrls = () => Object.values<ModelDef>(models).flatMap(getExternalUrls)
