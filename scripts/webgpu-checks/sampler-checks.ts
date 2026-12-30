import * as tf from "@tensorflow/tfjs"
import { pickToken, TfjsTokenModel, type GenerateOptions } from "@/agent/backends/tfjs"
import { GpuSampler, type SamplingOptions } from "@/model/gpu-sampler"
import { RMSNormalization } from "@/model/layers/rms-normalization"
import { RotaryGroupQueryAttention } from "@/model/layers/rotary-group-query-attention"
import type { Log } from "./checks"

// Sampling on the GPU (src/model/gpu-sampler.ts) vs pickToken in JS, and the answers of TfjsTokenModel, which starts
// the next forward pass before a token is read, vs its loop in JS

const VOCAB = 300 // more than a block of the sampler, and not a multiple of it

const apply = (layer: tf.layers.Layer, x: tf.SymbolicTensor | tf.SymbolicTensor[]) =>
  layer.apply(x) as tf.SymbolicTensor

function createDecoder() {
  const input = tf.input({ shape: [8], dtype: "int32" })
  let x = apply(tf.layers.embedding({ inputDim: VOCAB, outputDim: 64 }), input)
  for (let i = 0; i < 2; i++) {
    const h = apply(RMSNormalization.constructorFunc({}), x)
    const config = { headDim: 16, numQueryHeads: 4, numKeyValueHeads: 2 }
    const attention = RotaryGroupQueryAttention.constructorFunc(config)
    const attended = attention.apply([h, h], { useCausalMask: true }) as tf.SymbolicTensor
    x = apply(tf.layers.add(), [x, attended])
  }
  const logits = apply(tf.layers.dense({ units: VOCAB }), x)
  const outputs = apply(tf.layers.activation({ activation: "softmax" }), logits)
  return tf.model({ inputs: input, outputs })
}

async function sample(sampler: GpuSampler, logits: tf.Tensor) {
  const token = sampler.next(logits)
  const [value] = await token.data()
  token.dispose()
  return value
}

// the JS loop, private: generate() only uses it if it has to
type JsLoop = {
  generateInJs: (
    prompt: number[],
    maxTokens: number,
    options: GenerateOptions,
  ) => AsyncGenerator<number>
}

async function collect(tokens: AsyncGenerator<number, void>, onToken?: (tokens: number[]) => void) {
  const all: number[] = []
  for await (const token of tokens) {
    all.push(token)
    onToken?.(all)
  }
  return all
}

const same = (a: number[], b: number[]) => a.length === b.length && a.every((t, i) => t === b[i])

const formatProbs = (ps: number[]) => ps.map((p) => p.toFixed(3)).join(" ")

export async function runSamplerChecks(log: Log) {
  const result = { passed: 0, failed: [] as string[] }
  const check = (name: string, ok: boolean, info = "") => {
    if (ok) result.passed++
    else result.failed.push(name)
    log(`  ${ok ? "ok  " : "FAIL"} ${name}${info ? `: ${info}` : ""}`)
  }
  const memBefore = tf.memory().numTensors

  log("[sampling on the GPU vs JS]")
  for (const vocabSize of [11, 256, VOCAB, 65536, 128000]) {
    let numSame = 0
    const numRounds = 5
    const numTokens = 20
    for (let round = 0; round < numRounds; round++) {
      // one half: only negative logits
      const mean = round % 2 ? -20 : 0
      const logits = tf.randomNormal([1, 1, vocabSize], mean, 1)
      const values = (await logits.data()) as Float32Array
      // the best ones as seen tokens: the penalty matters
      const best = [...values.keys()].toSorted((a, b) => values[b] - values[a]).slice(0, 3)
      const seen = new Set(best)
      const options = { temperature: 0, repetitionPenalty: 1.1 }
      const sampler = new GpuSampler(vocabSize, seen, options)
      for (let i = 0; i < numTokens; i++) {
        const expected = pickToken(values, seen, options)
        if ((await sample(sampler, logits)) === expected) numSame++
        seen.add(expected)
      }
      sampler.dispose()
      logits.dispose()
    }
    const total = numRounds * numTokens
    check(`most likely token of ${vocabSize}, penalty`, numSame === total, `${numSame}/${total}`)
  }
  {
    // equal logits: the first token, as in JS
    const values = new Float32Array(1000).fill(-1)
    for (const token of [999, 700, 321, 257 + 64]) values[token] = 2
    const logits = tf.tensor1d(values)
    const sampler = new GpuSampler(1000, [], {})
    const token = await sample(sampler, logits)
    check("equal logits", token === pickToken(values, [], {}), `token ${token}`)
    sampler.dispose()
    logits.dispose()
  }

  // sampled tokens: the probabilities of the softmax, and never one of the 128000 unlikely tokens
  for (const temperature of [0.1, 0.8]) {
    const values = new Float32Array(128000).fill(-100)
    // spread over the vocabulary, differences for this temperature
    const likely = [5, 6, 70000, 127999]
    const scores = [1, 0.5, 2, 0]
    for (const [i, token] of likely.entries()) values[token] = 3 + scores[i] * temperature
    const logits = tf.tensor1d(values)
    const numSamples = 4000
    const counts = new Map<number, number>()
    const sampler = new GpuSampler(values.length, [], { temperature })
    const pending: tf.Tensor[] = []
    for (let i = 0; i < numSamples; i++) pending.push(sampler.next(logits))
    const samples = tf.concat(pending)
    for (const token of await samples.data()) counts.set(token, (counts.get(token) ?? 0) + 1)
    const total = scores.reduce((sum, s) => sum + Math.exp(s), 0)
    const expected = scores.map((s) => Math.exp(s) / total)
    const actual = likely.map((token) => (counts.get(token) ?? 0) / numSamples)
    const numOthers = [...counts.keys()].filter((token) => !likely.includes(token)).length
    // more than 4 standard deviations
    const isClose = actual.every((p, i) => Math.abs(p - expected[i]) < 0.035)
    const info = `${formatProbs(actual)}, expected ${formatProbs(expected)}, ${numOthers} unlikely tokens`
    check(`probabilities, temperature ${temperature}`, isClose && !numOthers, info)
    sampler.dispose()
    tf.dispose([...pending, samples, logits])
  }

  log("[answers with the next forward pass ahead vs the loop in JS]")
  const model = createDecoder()
  const tokenModel = new TfjsTokenModel(model)
  const prompt = Array.from({ length: 200 }, (_, i) => (i * i + 3) % VOCAB) // two chunks
  const inJs = (text: number[], maxTokens: number, options: SamplingOptions) =>
    collect((tokenModel as unknown as JsLoop).generateInJs(text, maxTokens, options))

  const options = { temperature: 0, repetitionPenalty: 3 } // high: not always the same few tokens
  const expected = await inJs(prompt, 60, options)
  await inJs([7], 1, options) // no cached prompt
  const answer = await collect(tokenModel.generate(prompt, { ...options, maxTokens: 60 }))
  check("same answer", same(answer, expected), `${new Set(answer).size} different tokens`)
  const cached = tokenModel.countCached([...prompt, ...answer])
  check("max. tokens: no pass after the last one", cached === prompt.length + 59, `${cached}`)

  // the next text continues with the end token (e.g. after a tool call)
  const start = await (async () => {
    const tokens: number[] = []
    for await (const token of tokenModel.generate(prompt, { ...options, keepPrompt: true })) {
      tokens.push(token)
      if (tokens.length === 10) break
    }
    return tokens
  })()
  const next = [...prompt, ...start, 4, 5]
  const numCached = tokenModel.countCached(next)
  check("stopped by the caller: all tokens are cached", numCached === next.length - 2)
  const continued = await collect(tokenModel.generate(next, { ...options, maxTokens: 20 }))
  // before the reset below: the kept prompt without the answer
  const other = [...prompt, (start[0] + 1) % VOCAB, 8]
  check("kept prompt", tokenModel.countCached(other) === prompt.length)
  const fromPrompt = await collect(tokenModel.generate(other, { ...options, maxTokens: 20 }))
  tokenModel.reset()
  check("continued answer", same(continued, await inJs(next, 20, options)))
  tokenModel.reset()
  check("answer from the kept prompt", same(fromPrompt, await inJs(other, 20, options)))

  // aborted while a token is read (not by the caller between two tokens)
  const controller = new AbortController()
  const aborted = await collect(
    tokenModel.generate(prompt, { ...options, signal: controller.signal }),
    (tokens) => tokens.length === 5 && void Promise.resolve().then(() => controller.abort()),
  )
  const afterAbort = [...prompt, ...aborted, 1]
  const isCached = tokenModel.countCached(afterAbort) === afterAbort.length - 1
  check(
    "aborted: the answer is cached",
    aborted.length <= 6 && isCached,
    `${aborted.length} tokens`,
  )

  tokenModel.reset()
  const { numTensors } = tf.memory()
  for (let i = 0; i < 3; i++) {
    await collect(
      tokenModel.generate(prompt, { temperature: 0.5, maxTokens: 10, keepPrompt: true }),
    )
    tokenModel.reset()
  }
  const numLeaked = tf.memory().numTensors - numTensors
  check("no leaks", numLeaked === 0, `${numLeaked} tensors`)

  // disposed during an answer (chat closed): it ends, without an error if it was aborted before
  const closing = new AbortController()
  const last = tokenModel.generate(prompt, { signal: closing.signal })
  await last.next()
  const pendingToken = last.next()
  closing.abort()
  tokenModel.dispose()
  await pendingToken
  check("disposed during an answer", !!(await last.next()).done)
  log(`  tensors: ${memBefore} → ${tf.memory().numTensors} (RoPE table)`)
  return result
}
