import * as tf from "@tensorflow/tfjs"
import { freeUnusedGpuBuffers, MAX_UNUSED_BYTES } from "@/model/free-gpu-buffers"
import { IncrementalActivations } from "@/model/incremental-activations"
import { loadPretrained } from "@/model/load-pretrained"
import { getModelDef } from "@/model/models"
import { useLocalModelFiles } from "./chat-speed"
import { MATMUL_CONFIG } from "@/model/packed/programs"
import { maxRelDiff, type Log } from "./checks"

// how fast LFM3-1.7B reads a long prompt (the time to the first token), with the real weights:
// pnpm test:webgpu prefill (matrix products with 16-bit and 32-bit floats)
// pnpm test:webgpu prefill 64 128 256 (compares chunk sizes)
// pnpm test:webgpu prefill-profile 128 (GPU time per program for a chunk at the start and at the end of the prompt)

const NUM_TOKENS = 2816 // a system prompt with tools and some turns, divisible by the chunk sizes
const CHUNK_SIZES = [128]
const NUM_ROUNDS = 2

const getTokens = (length: number) => Array.from({ length }, (_, i) => (i * 7919 + 13) % 100000) // the ids don't matter for the speed

const isChunkArg = (arg: string) => /^\d+$/.test(arg)

async function loadDecoder() {
  const restore = useLocalModelFiles()
  try {
    const model = await loadPretrained(getModelDef("lfm3-1.7b")!)
    const output = model.outputs[0].inputs[0] ?? model.outputs[0] // logits
    const decoder = new IncrementalActivations(model, [output], { isLastOnly: true })
    const dispose = () => {
      decoder.dispose()
      model.dispose()
    }
    return { decoder, output, dispose }
  } finally {
    restore()
  }
}

type Decoder = Awaited<ReturnType<typeof loadDecoder>>

// as TfjsTokenModel: the logits after the last token
async function prefill({ decoder, output }: Decoder, tokens: number[], chunk: number) {
  decoder.reset()
  for (let end = chunk; ; end += chunk) {
    const [logits] = decoder.update(tokens.slice(0, end), [output])!
    if (end >= tokens.length) return logits
    logits.dispose()
    freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
    await new Promise((resolve) => setTimeout(resolve, 0))
  }
}

export async function measurePrefill(log: Log, args: string[]) {
  const chunkArgs = args.filter(isChunkArg).map(Number)
  const chunks = chunkArgs.length ? chunkArgs : CHUNK_SIZES
  const variants = chunks.flatMap((chunk) => [false, true].map((useF16) => ({ chunk, useF16 })))
  const { useF16: current } = MATMUL_CONFIG
  const model = await loadDecoder()
  const run = async ({ chunk, useF16 }: (typeof variants)[number], numTokens: number) => {
    MATMUL_CONFIG.useF16 = useF16
    const start = performance.now()
    const logits = await prefill(model, getTokens(numTokens), chunk)
    const values = (await logits.data()) as Float32Array
    logits.dispose()
    return { ms: performance.now() - start, values }
  }
  try {
    for (const v of variants) await run(v, 2 * v.chunk) // warmup: pipelines
    const runs = variants.map((): Awaited<ReturnType<typeof run>>[] => [])
    const order = [...variants.keys()]
    for (let round = 0; round < NUM_ROUNDS; round++)
      for (const i of round % 2 ? order.toReversed() : order)
        runs[i].push(await run(variants[i], NUM_TOKENS))
    const reference = tf.tensor1d(runs[0][0].values)
    for (const [i, { chunk, useF16 }] of variants.entries()) {
      const ms = Math.min(...runs[i].map((r) => r.ms))
      const { values } = runs[i][0]
      const logits = tf.tensor1d(values)
      const diff = await maxRelDiff(logits, reference)
      logits.dispose()
      const max = values.reduce((a, b) => Math.max(a, b))
      log(
        `  ${useF16 ? "f16" : "f32"}, chunks of ${chunk}: ${NUM_TOKENS} tokens in ${ms.toFixed(0)} ms ` +
          `(${((1000 * NUM_TOKENS) / ms).toFixed(0)} tokens/s), runs: ${runs[i].map((r) => r.ms.toFixed(0)).join(", ")}, ` +
          `next token ${values.indexOf(max)} (logit ${max.toFixed(3)}), rel. diff ${diff.toExponential(1)}`,
      )
    }
    reference.dispose()
  } finally {
    MATMUL_CONFIG.useF16 = current
    model.dispose()
  }
}

type Timer = { name: string; query: Promise<number> }

export async function profilePrefill(log: Log, args: string[]) {
  const chunk = Number(args.find(isChunkArg) ?? 128)
  const model = await loadDecoder()
  const tokens = getTokens(NUM_TOKENS)
  const backend = tf.backend() as unknown as { activeTimers?: Timer[] | null }
  const profileChunk = async (end: number) => {
    const timers: Timer[] = []
    backend.activeTimers = timers
    const [logits] = model.decoder.update(tokens.slice(0, end), [model.output])!
    backend.activeTimers = null
    await logits.data()
    logits.dispose()
    const byName = new Map<string, { count: number; ms: number }>()
    for (const { name, query } of timers) {
      const entry = byName.get(name) ?? { count: 0, ms: 0 }
      byName.set(name, { count: entry.count + 1, ms: entry.ms + (await query) })
    }
    const total = [...byName.values()].reduce((sum, e) => sum + e.ms, 0)
    log(`  tokens ${end - chunk} to ${end}: ${total.toFixed(1)} ms in ${timers.length} programs`)
    for (const [name, { count, ms }] of [...byName].toSorted((a, b) => b[1].ms - a[1].ms)) {
      if (ms < total / 200) continue
      log(`    ${name.padEnd(28)} ${ms.toFixed(1).padStart(7)} ms  × ${count}`)
    }
  }
  ;(await prefill(model, tokens.slice(0, 2 * chunk), chunk)).dispose() // warmup
  model.decoder.reset()
  await profileChunk(chunk)
  ;(await prefill(model, tokens.slice(0, NUM_TOKENS - chunk), chunk)).dispose()
  await profileChunk(NUM_TOKENS)
  model.dispose()
}
