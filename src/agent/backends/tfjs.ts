import type * as tf from "@tensorflow/tfjs"
import { sampleNextToken } from "@/data/next-token"
import {
  freeAllUnusedGpuBuffers,
  freeUnusedGpuBuffers,
  MAX_UNUSED_BYTES,
} from "@/model/free-gpu-buffers"
import { canSampleOnGpu, GpuSampler } from "@/model/gpu-sampler"
import { IncrementalActivations, type Tap } from "@/model/incremental-activations"
import type { ChatOptions } from "../types"

// long prompts in chunks: less memory, and the page can render in between
const PREFILL_CHUNK = 128
const DEFAULT_MAX_TOKENS = 512
// The attention scores [heads, chunk, positions] have to fit into a buffer: WebGPU guarantees only 128 MiB, which are
// 128 x 16384 with the 16 heads of LFM3
const MAX_CHUNK_SCORES = PREFILL_CHUNK * 16384

// end of the next chunk after the first numCached tokens
export function getChunkEnd(numCached: number, numTokens: number) {
  let size = PREFILL_CHUNK
  while (size > 1 && size * (numCached + size) > MAX_CHUNK_SCORES) size /= 2
  return Math.min(numCached + size, numTokens)
}

// Shows the layer outputs of the last positions during the generation
export interface TokenModelTap extends Tap {
  numPositions: number // of a long prompt, only the last ones are tapped: the others are computed at full speed
  chunkSize: number // tapped positions at once, they need the memory for all outputs
  clear?: () => void // there is no text anymore
}

// as getChunkEnd, isTapped: the chunk is for the tap
export function getTappedChunk(
  numCached: number,
  numTokens: number,
  { numPositions, chunkSize }: Pick<TokenModelTap, "numPositions" | "chunkSize">,
) {
  const start = Math.max(numTokens - numPositions, 0)
  const isTapped = numCached >= start
  const end = getChunkEnd(numCached, isTapped ? numTokens : start)
  return { end: isTapped ? Math.min(end, numCached + chunkSize) : end, isTapped }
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
  private tap?: TokenModelTap
  private replayed?: ReturnType<IncrementalActivations["getTexts"]> // while replay runs, or if it was interrupted

  constructor(private model: tf.LayersModel) {
    const logits = getLogits(model)
    this.hasLogits = !!logits
    this.output = logits ?? model.outputs[0]
    this.decoder = new IncrementalActivations(model, [this.output], { isLastOnly: true })
  }

  async *generate(prompt: number[], options: GenerateOptions = {}): AsyncGenerator<number, void> {
    const { maxTokens = DEFAULT_MAX_TOKENS } = options
    this.replayed = undefined
    if (maxTokens <= 0 || options.signal?.aborted) return
    const useGpu = this.hasLogits && canSampleOnGpu(options)
    yield* useGpu
      ? this.generateOnGpu(prompt, maxTokens, options)
      : this.generateInJs(prompt, maxTokens, options)
  }

  // Picks the tokens on the GPU and starts the next forward pass before the token is read: the GPU doesn't have to
  // wait for JS. When the caller stops, the last token is already computed, but it's also part of the text.
  // For the same reason, the token that is read during an abort is still returned: otherwise the cached text would
  // have one more token than the answer, and a later prompt with this answer would start over
  private async *generateOnGpu(
    prompt: number[],
    maxTokens: number,
    { signal, keepPrompt, ...sampling }: GenerateOptions,
  ) {
    const tokens = [...prompt]
    let logits = await this.predict(tokens, signal)
    if (!logits) return
    if (keepPrompt) this.decoder.setCheckpoint() // before the next token is added
    const sampler = new GpuSampler(logits.size, prompt, sampling)
    let gpuToken: tf.Tensor | undefined
    try {
      for (let i = 1; ; i++) {
        gpuToken = sampler.next(logits)
        logits.dispose()
        const reading = gpuToken.data() // also submits the pending commands
        this.decoder.setTap(this.tap)
        const next =
          i < maxTokens ? this.decoder.updateWithGpuToken(tokens, gpuToken, this.output) : undefined
        if (next) logits = next.output
        const [token] = await reading
        gpuToken.dispose()
        freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
        next?.setToken(token)
        tokens.push(token)
        yield token
        if (i >= maxTokens || signal?.aborted) return
        if (!next) throw new Error("Model is disposed")
      }
    } finally {
      logits.dispose()
      gpuToken?.dispose()
      sampler.dispose()
    }
  }

  private async *generateInJs(
    prompt: number[],
    maxTokens: number,
    { signal, keepPrompt, ...sampling }: GenerateOptions,
  ) {
    const tokens = [...prompt]
    const seen = new Set(prompt)
    for (let i = 0; i < maxTokens; i++) {
      if (signal?.aborted) return
      const output = await this.predict(tokens, signal)
      if (!output) return
      const values = await readAndDispose(output)
      if (signal?.aborted) return
      if (i === 0 && keepPrompt) this.decoder.setCheckpoint()
      const token = pickToken(this.hasLogits ? values : values.map(Math.log), seen, sampling)
      tokens.push(token)
      seen.add(token)
      yield token
    }
  }

  // also during a generation, from the next token on. The output of the tap: the logits of the next token
  setTap(tap?: TokenModelTap) {
    this.tap = tap
  }

  // Computes the last text again, to show it with a new tap: the state can't go back to earlier positions. It has the
  // same state (KV cache) afterwards. Has to be aborted before the next generation. maxTokens: not for longer texts
  async replay(signal?: AbortSignal, maxTokens = Infinity) {
    const texts = (this.replayed ??= this.decoder.getTexts())
    const { text, checkpoint } = texts
    if (!text.length) this.tap?.clear?.() // it can still show an earlier one
    if (text.length && text.length <= maxTokens && !text.includes(-1)) {
      this.decoder.reset()
      if (checkpoint && isStart(checkpoint, text)) {
        const output = await this.predict(checkpoint, signal, text.length)
        output?.dispose()
        if (!output || signal?.aborted) return
        this.decoder.setCheckpoint()
      }
      const output = await this.predict(text, signal)
      output?.dispose()
      if (!output || signal?.aborted) return
    }
    if (this.replayed === texts) this.replayed = undefined
  }

  countCached(tokens: number[]) {
    return this.decoder.countCached(tokens)
  }

  // forgets the text, also in the tap. A running replay has to be aborted before
  reset() {
    this.replayed = undefined
    this.decoder.reset()
    this.tap?.clear?.()
  }

  // also disposes the model and frees its GPU memory. keepModel: it's still used elsewhere
  dispose({ keepModel = false } = {}) {
    this.tap = undefined
    this.decoder.dispose()
    if (!keepModel) this.model.dispose()
    freeAllUnusedGpuBuffers()
  }

  // logits (or probabilities, see hasLogits) of the next token
  // numTokens: of the whole text, if there are more to come
  private async predict(tokens: number[], signal?: AbortSignal, numTokens = tokens.length) {
    let end = this.countCached(tokens)
    for (;;) {
      if (this.tap) {
        const chunk = getTappedChunk(end, numTokens, this.tap)
        this.decoder.setTap(chunk.isTapped ? this.tap : undefined)
        end = Math.min(chunk.end, tokens.length)
      } else {
        this.decoder.setTap(undefined)
        end = getChunkEnd(end, tokens.length)
      }
      const output = this.decoder.update(tokens.slice(0, end), [this.output])?.[0]
      if (!output) throw new Error("Model is disposed")
      if (end === tokens.length) return output
      output.dispose()
      freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
      await new Promise((resolve) => setTimeout(resolve, 0)) // rendering, input
      if (signal?.aborted) return
    }
  }
}

const isStart = (start: number[], tokens: number[]) =>
  start.length > 0 && start.length < tokens.length && start.every((t, i) => t === tokens[i])

async function readAndDispose(output: tf.Tensor) {
  try {
    return (await output.data()) as Float32Array
  } finally {
    output.dispose()
    freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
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
