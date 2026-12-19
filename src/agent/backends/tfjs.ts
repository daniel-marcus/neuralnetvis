import type * as tf from "@tensorflow/tfjs"
import { sampleNextToken } from "@/data/next-token"
import { freeAllUnusedGpuBuffers, freeUnusedGpuBuffers } from "@/model/free-gpu-buffers"
import { IncrementalActivations } from "@/model/incremental-activations"
import type { ChatOptions } from "../types"

// The model computes the probabilities of the whole vocabulary at every new position (LFM2.5: 65536 floats),
// although only the last one is needed: long prompts in chunks
const PREFILL_CHUNK = 128

const MAX_UNUSED_BYTES = 512e6 // GPU buffers that tfjs keeps for new tensors

export interface GenerateOptions extends ChatOptions {
  signal?: AbortSignal
}

// a model that continues a token sequence, the caller decides when to stop (e.g. at the end of the message)
export interface TokenModel {
  generate: (tokens: number[], options?: GenerateOptions) => AsyncGenerator<number, void>
  countCached: (tokens: number[]) => number // tokens that don't have to be computed again
}

/**
 * Generates tokens with a tfjs model (decoder-only transformer) without a scene. The KV cache is kept between
 * the calls: if the tokens continue the previous ones, only the new ones are computed.
 */
export class TfjsTokenModel implements TokenModel {
  private decoder: IncrementalActivations
  private cached: number[] = []

  constructor(private model: tf.LayersModel) {
    this.decoder = new IncrementalActivations(model, model.outputs)
  }

  async *generate(
    prompt: number[],
    { maxTokens = 512, signal, ...sampling }: GenerateOptions = {},
  ): AsyncGenerator<number, void> {
    const tokens = [...prompt]
    for (let i = 0; i < maxTokens; i++) {
      if (signal?.aborted) return
      const probs = await this.predict(tokens, signal)
      if (!probs || signal?.aborted) return
      const token = pickToken(probs, sampling)
      tokens.push(token)
      yield token
    }
  }

  countCached(tokens: number[]) {
    const { cached } = this
    const isContinued =
      cached.length <= tokens.length && cached.every((token, i) => token === tokens[i])
    return isContinued ? cached.length : 0
  }

  reset() {
    this.decoder.reset()
    this.cached = []
  }

  // also disposes the model and frees its GPU memory
  dispose() {
    this.decoder.dispose()
    this.model.dispose()
    freeAllUnusedGpuBuffers()
  }

  // probabilities of the next token
  private async predict(tokens: number[], signal?: AbortSignal) {
    let end = this.countCached(tokens)
    for (;;) {
      end = Math.min(end + PREFILL_CHUNK, tokens.length)
      this.cached = tokens.slice(0, end)
      const probs = this.decoder.update(this.cached, this.model.outputs)?.[0]
      if (!probs) throw new Error("Model is disposed")
      try {
        if (end === tokens.length) return (await probs.data()) as Float32Array
      } finally {
        probs.dispose()
        freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
      }
      await new Promise((resolve) => setTimeout(resolve, 0)) // rendering, input
      if (signal?.aborted) return
    }
  }
}

function pickToken(probs: Float32Array, { temperature = 0, topP }: ChatOptions) {
  return temperature > 0 ? sampleNextToken(probs, { temperature, topP }) : argMax(probs)
}

function argMax(values: Float32Array) {
  let best = 0
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i
  return best
}
