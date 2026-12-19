import { StreamDecoder, type TokenCodec } from "./lfm2-codec"
import { ANSWER_START, renderMessage, renderSystem } from "./lfm2-template"
import { parseToolCalls } from "./lfm2-tool-calls"
import type {
  AssistantMessage,
  ChatBackend,
  ChatChunk,
  ChatRequest,
  ChatResult,
  Message,
  ToolDef,
} from "../types"
import type { TokenModel } from "./tfjs"

const DEFAULT_MAX_TOKENS = 512

interface Lfm2Options {
  name: string
  contextLength: number // prompt and answers of the whole chat
}

// LFM2.5 with its chat template and tool calls
export class Lfm2Backend implements ChatBackend {
  name: string
  contextLength: number
  // The answers' tokens as they were generated: encoding their text again could give other tokens, then the
  // KV cache would start over. Messages from elsewhere (or copies) are encoded with the template
  private generated = new WeakMap<Message, number[]>()
  private endToken: number
  private callStart: number
  private callEnd: number

  constructor(
    private model: TokenModel,
    private codec: TokenCodec,
    { name, contextLength }: Lfm2Options,
  ) {
    this.name = name
    this.contextLength = contextLength
    const getToken = (text: string) => codec.encode(text)[0]
    this.endToken = getToken("<|im_end|>")
    this.callStart = getToken("<|tool_call_start|>")
    this.callEnd = getToken("<|tool_call_end|>")
  }

  async *chat({
    messages,
    tools,
    options: { maxTokens = DEFAULT_MAX_TOKENS, ...sampling } = {},
    signal,
  }: ChatRequest): AsyncGenerator<ChatChunk, void> {
    const prompt = this.encodePrompt(messages, tools)
    const space = this.contextLength - prompt.length
    if (space <= 0) {
      throw new Error(`context is full (${prompt.length} of ${this.contextLength} tokens)`)
    }
    const cachedTokens = this.model.countCached(prompt)
    const start = performance.now()
    let [firstTokenTime, lastTokenTime] = [start, start]

    const tokens: number[] = []
    const decoder = new StreamDecoder(this.codec)
    let content = ""
    let isCall = false
    const limit = Math.min(maxTokens, space)
    for await (const token of this.model.generate(prompt, {
      ...sampling,
      maxTokens: limit,
      signal,
    })) {
      tokens.push(token)
      lastTokenTime = performance.now()
      if (tokens.length === 1) firstTokenTime = lastTokenTime
      if (token === this.endToken) break
      if (token === this.callStart) {
        isCall = true
        yield { type: "toolCallStart" }
      } else if (token === this.callEnd) isCall = false
      else if (!isCall) {
        const text = decoder.push(token)
        content += text
        if (text) yield { type: "text", text }
      }
    }
    const rest = decoder.flush()
    if (rest) yield { type: "text", text: rest }

    const output = this.codec.decode(tokens)
    const isFinished = tokens.at(-1) === this.endToken
    const { calls, error } = isFinished ? parseToolCalls(output) : { calls: [], error: undefined }
    const message: AssistantMessage = { role: "assistant", content: (content + rest).trim() }
    if (calls.length) message.toolCalls = calls
    this.generated.set(message, isFinished ? tokens : [...tokens, this.endToken])

    const seconds = (lastTokenTime - firstTokenTime) / 1000
    const result: ChatResult = {
      message,
      finishReason: isFinished
        ? "stop"
        : signal?.aborted
          ? "aborted"
          : space <= maxTokens
            ? "context"
            : "length",
      error,
      stats: {
        promptTokens: prompt.length,
        cachedTokens,
        outputTokens: tokens.length,
        firstTokenMs: tokens.length ? firstTokenTime - start : undefined,
        tokensPerSec: seconds > 0 ? (tokens.length - 1) / seconds : undefined,
      },
      raw: { prompt: this.codec.decode(prompt), output },
    }
    yield { type: "done", result }
  }

  private encodePrompt(messages: Message[], tools?: ToolDef[]) {
    const [first] = messages
    const systemPrompt = first?.role === "system" ? first.content : undefined
    const tokens: number[] = []
    let text = renderSystem(systemPrompt, tools) // not encoded yet
    for (const message of first?.role === "system" ? messages.slice(1) : messages) {
      const generated = this.generated.get(message)
      if (generated) {
        tokens.push(...this.codec.encode(text + ANSWER_START), ...generated)
        text = "\n"
      } else text += renderMessage(message)
    }
    tokens.push(...this.codec.encode(text + ANSWER_START))
    return tokens
  }
}
