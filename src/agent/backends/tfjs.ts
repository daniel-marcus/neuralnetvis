import type * as tf from "@tensorflow/tfjs"
import { sampleNextToken } from "@/data/next-token"
import {
  freeAllUnusedGpuBuffers,
  freeUnusedGpuBuffers,
  MAX_UNUSED_BYTES,
} from "@/model/free-gpu-buffers"
import { IncrementalActivations } from "@/model/incremental-activations"
import type { ChatOptions } from "../types"

// long prompts in chunks: less memory, and the page can render in between
const PREFILL_CHUNK = 128
// The attention scores [heads, chunk, positions] have to fit into a buffer: WebGPU guarantees only 128 MiB, which are
// 128 x 16384 with the 16 heads of LFM3
const MAX_CHUNK_SCORES = PREFILL_CHUNK * 16384

// end of the next chunk after the first numCached tokens
export function getChunkEnd(numCached: number, numTokens: number) {
  let size = PREFILL_CHUNK
  while (size > 1 && size * (numCached + size) > MAX_CHUNK_SCORES) size /= 2
  return Math.min(numCached + size, numTokens)
}

export interface GenerateOptions extends ChatOptions {
  signal?: AbortSignal
  // a later prompt may start with this one, but not with its answer: keeps the KV cache of the prompt (only of the
  // last one with this option)
  keepPrompt?: boolean
}

// a model that continues a token sequence, the caller decides when to stop (e.g. at the end of the message)
export interface TokenModel {
  generate: (tokens: number[], options?: GenerateOptions) => AsyncGenerator<number, void>
  countCached: (tokens: number[]) => number // tokens that don't have to be computed again
}

/**
 * Generates tokens with a tfjs model (decoder-only transformer) without a scene. The KV cache is kept between
 * the calls: if the tokens continue the previous ones (or a kept prompt), only the new ones are computed.
 */
export class TfjsTokenModel implements TokenModel {
  private decoder: IncrementalActivations
  private output: tf.SymbolicTensor
  private hasLogits: boolean

  constructor(private model: tf.LayersModel) {
    const logits = getLogits(model)
    this.hasLogits = !!logits
    this.output = logits ?? model.outputs[0]
    this.decoder = new IncrementalActivations(model, [this.output], { isLastOnly: true })
  }

  async *generate(
    prompt: number[],
    { maxTokens = 512, signal, keepPrompt, ...sampling }: GenerateOptions = {},
  ): AsyncGenerator<number, void> {
    const tokens = [...prompt]
    const seen = new Set(prompt)
    for (let i = 0; i < maxTokens; i++) {
      if (signal?.aborted) return
      const logits = await this.predict(tokens, signal)
      if (!logits || signal?.aborted) return
      if (i === 0 && keepPrompt) this.decoder.setCheckpoint()
      const token = pickToken(logits, seen, sampling)
      tokens.push(token)
      seen.add(token)
      yield token
    }
  }

  countCached(tokens: number[]) {
    return this.decoder.countCached(tokens)
  }

  reset() {
    this.decoder.reset()
  }

  // also disposes the model and frees its GPU memory
  dispose() {
    this.decoder.dispose()
    this.model.dispose()
    freeAllUnusedGpuBuffers()
  }

  // logits of the next token
  private async predict(tokens: number[], signal?: AbortSignal) {
    let end = this.countCached(tokens)
    for (;;) {
      end = getChunkEnd(end, tokens.length)
      const output = this.decoder.update(tokens.slice(0, end), [this.output])?.[0]
      if (!output) throw new Error("Model is disposed")
      try {
        if (end === tokens.length) {
          const values = (await output.data()) as Float32Array
          return this.hasLogits ? values : values.map(Math.log)
        }
      } finally {
        output.dispose()
        freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
      }
      await new Promise((resolve) => setTimeout(resolve, 0)) // rendering, input
      if (signal?.aborted) return
    }
  }
}

// before the softmax layer at the end of the model
function getLogits(model: tf.LayersModel) {
  const [output] = model.outputs
  const { activation } = output.sourceLayer.getConfig()
  const isSoftmax = output.sourceLayer.getClassName() === "Activation" && activation === "softmax"
  return isSoftmax ? output.inputs[0] : undefined
}

// seen: all tokens of the text so far
export function pickToken(
  modelLogits: Float32Array,
  seen: Iterable<number>,
  { temperature = 0, topP, repetitionPenalty = 1 }: ChatOptions,
) {
  let logits = modelLogits
  if (repetitionPenalty !== 1) {
    logits = logits.slice() // tfjs keeps the array as the values of the tensor, e.g. for the same prompt again
    // as in Hugging Face transformers (Keskar et al. 2019)
    for (const token of seen) {
      logits[token] *= logits[token] < 0 ? repetitionPenalty : 1 / repetitionPenalty
    }
  }
  const best = argMax(logits)
  if (temperature <= 0) return best
  // only the tokens that are at most e^CUTOFF less likely than the best one (the others together have less than
  // vocabSize · e^-CUTOFF of its probability): a few instead of the whole vocabulary (LFM3: 128000, 2.8 ms per token)
  const max = logits[best]
  const min = max - CUTOFF * temperature
  const candidates: number[] = []
  for (let token = 0; token < logits.length; token++)
    if (logits[token] >= min) candidates.push(token)
  // relative to the best token, not normalized
  const probs = candidates.map((token) => Math.exp((logits[token] - max) / temperature))
  return candidates[sampleNextToken(probs, { temperature: 1, topP })]
}

const CUTOFF = 30 // e^-30 ≈ 1e-13

function argMax(values: Float32Array) {
  let best = 0
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i
  return best
}
