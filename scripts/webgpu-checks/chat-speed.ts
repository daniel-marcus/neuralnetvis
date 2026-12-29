import * as tf from "@tensorflow/tfjs"
import * as THREE from "three/webgpu"
import { BrowserBackend } from "@/agent/backends/browser"
import { loadCodec } from "@/agent/backends/codec"
import { gpt2Format, tinyStoriesFormat } from "@/agent/backends/completion-format"
import { lfm2Format } from "@/agent/backends/lfm2-template"
import { lfm3Format } from "@/agent/backends/lfm3-template"
import { TfjsTokenModel } from "@/agent/backends/tfjs"
import { loadPretrained } from "@/model/load-pretrained"
import { fetchTokenizer } from "@/model/model-cache"
import { getModelDef } from "@/model/models"
import { MATVEC_CONFIG, type MatVecConfig } from "@/model/packed/programs"
import { SceneTap } from "@/model/scene-tap"
import { isWebGPUBackend } from "@/utils/webgpu"
import { createLayers } from "./scene-checks"
import type { Log } from "./checks"

// tokens per second of LFM3-1.7B (or another one of MODELS) with the real weights and the backend of the chat, without
// its UI:
// pnpm test:webgpu chat (the current MATVEC_CONFIG)
// pnpm test:webgpu chat tap (without and with writing all layers into the buffers of the scene, not rendered)
// pnpm test:webgpu chat tap lfm2.5 (or gpt2, tinystories)
// pnpm test:webgpu chat 8/1/128 8/4/128 (compares configs: threadsPerRow/rowsPerThread/threads)

const HUGGING_FACE = "https://huggingface.co/"
const PROMPT = "Explain in detail how a transformer language model generates text."
const NUM_TOKENS = 256
const NUM_ROUNDS = 6

const MODELS = {
  "lfm2.5": {
    key: "lfm2.5-350m",
    options: { name: "LFM2.5-350M", format: lfm2Format, contextLength: 2048 },
  },
  lfm3: {
    key: "lfm3-1.7b",
    options: { name: "LFM3-1.7B", format: lfm3Format, contextLength: 32768 },
  },
  gpt2: {
    key: "gpt2",
    options: { name: "GPT-2", format: gpt2Format, contextLength: 256 },
  },
  tinystories: {
    key: "tinystories",
    options: { name: "TinyStories-3M", format: tinyStoriesFormat, contextLength: 256 },
  },
} as const
type ModelArg = keyof typeof MODELS

const isModelArg = (arg: string): arg is ModelArg => arg in MODELS

const isConfigArg = (arg: string) => /^\d+\/\d+\/\d+$/.test(arg)

const formatConfig = (c: MatVecConfig) => `${c.threadsPerRow}/${c.rowsPerThread}/${c.threads}`

function parseConfig(arg: string): MatVecConfig {
  const [threadsPerRow, rowsPerThread, threads] = arg.split("/").map(Number)
  return { threadsPerRow, rowsPerThread, threads }
}

// from .models instead of Hugging Face (see model-files.mts), and no second copy in the Cache Storage
export function useLocalModelFiles() {
  const originalFetch = window.fetch
  window.fetch = (input, init) => {
    const isExternal = typeof input === "string" && input.startsWith(HUGGING_FACE)
    return originalFetch(isExternal ? input.replace(HUGGING_FACE, "/huggingface/") : input, init)
  }
  Object.defineProperty(window, "caches", { value: undefined, configurable: true })
  return () => {
    window.fetch = originalFetch
    Reflect.deleteProperty(window, "caches") // the getter of the prototype again
  }
}

async function createTap(model: tf.LayersModel) {
  const { device } = tf.backend() as unknown as { device: GPUDevice }
  const renderer = new THREE.WebGPURenderer({ device })
  await renderer.init()
  if (!isWebGPUBackend(renderer.backend)) throw new Error("no WebGPU renderer")
  return new SceneTap(model, createLayers(model), renderer.backend)
}

async function loadModel({ key, options }: (typeof MODELS)[ModelArg]) {
  const restore = useLocalModelFiles()
  try {
    const modelDef = getModelDef(key)!
    const codec = await loadCodec(fetchTokenizer(modelDef))
    const layersModel = await loadPretrained(modelDef)
    const model = new TfjsTokenModel(layersModel)
    return { layersModel, model, backend: new BrowserBackend(model, codec, options) }
  } finally {
    restore()
  }
}

const median = (values: number[]) => {
  const sorted = values.toSorted((a, b) => a - b)
  const half = sorted.length / 2
  return (sorted[Math.ceil(half) - 1] + sorted[Math.floor(half)]) / 2
}

export async function measureChat(log: Log, parts: string[]) {
  const configArgs = parts.filter(isConfigArg)
  const withTap = parts.includes("tap")
  const modelInfo = MODELS[parts.find(isModelArg) ?? "lfm3"]
  log(`[speed: answers of ${modelInfo.options.name} in the chat]`)
  const current = { ...MATVEC_CONFIG }
  const matVecConfigs = configArgs.length ? configArgs.map(parseConfig) : [current]
  const configs = matVecConfigs.flatMap((config) =>
    (withTap ? [false, true] : [false]).map((isTapped) => ({ config, isTapped })),
  )
  const { layersModel, model, backend } = await loadModel(modelInfo)
  const tap = withTap ? await createTap(layersModel) : undefined

  const answer = async ({ config, isTapped }: (typeof configs)[number], maxTokens: number) => {
    Object.assign(MATVEC_CONFIG, config)
    model.setTap(isTapped ? tap : undefined)
    const messages = [{ role: "user" as const, content: PROMPT }]
    const options = { temperature: 0, repetitionPenalty: 1.1, maxTokens }
    for await (const chunk of backend.chat({ messages, options }))
      if (chunk.type === "done") return chunk.result
    throw new Error("no answer")
  }

  try {
    for (const config of configs) await answer(config, 32) // warmup: pipelines
    const speeds = configs.map((): number[] => [])
    const outputs = new Set<string>()
    const order = [...configs.keys()]
    for (let round = 0; round < NUM_ROUNDS; round++) {
      // alternating order: the GPU gets slower when it's warm
      for (const i of round % 2 ? order.toReversed() : order) {
        const { stats, raw } = await answer(configs[i], NUM_TOKENS)
        speeds[i].push(stats.tokensPerSec!)
        outputs.add(raw!.output)
      }
    }
    for (const [i, { config, isTapped }] of configs.entries()) {
      const speed = median(speeds[i])
      log(
        `  ${formatConfig(config)}${isTapped ? " with tap" : ""}: ${speed.toFixed(1)} tokens/s (${(1000 / speed).toFixed(1)} ms per token), ` +
          `runs: ${speeds[i].map((s) => s.toFixed(1)).join(", ")}`,
      )
    }
    if (outputs.size > 1) log(`  WARNING: ${outputs.size} different answers (temperature 0)`)
  } finally {
    Object.assign(MATVEC_CONFIG, current)
    tap?.dispose()
    model.dispose()
  }
}
