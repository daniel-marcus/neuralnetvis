import { StreamDecoder, type TokenCodec } from "./codec"
import type { ChatFormat } from "./chat-format"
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

interface BrowserBackendOptions {
  name: string
  format: ChatFormat
  contextLength: number // prompt and answers of the whole chat
}

type Phase = "thinking" | "text" | "toolCall" // of an answer

// A model in the browser with its chat template and tool calls
export class BrowserBackend implements ChatBackend {
  name: string
  contextLength: number
  supportsTools: boolean
  isCompletion: boolean
  // The answers' tokens as they were generated: encoding their text again could give other tokens, then the
  // KV cache would start over. Messages from elsewhere (or copies) are encoded with the template
  private generated = new WeakMap<Message, number[]>()
  private format: ChatFormat
  private endToken: number
  private callStart?: number
  private callEnd?: number
  private thinkingEnd?: number

  constructor(
    private model: TokenModel,
    private codec: TokenCodec,
    { name, format, contextLength }: BrowserBackendOptions,
  ) {
    this.name = name
    this.contextLength = contextLength
    this.format = format
    this.isCompletion = !!format.isCompletion
    this.supportsTools = !format.isCompletion
    const getToken = (text: string) => codec.encode(text)[0]
    this.endToken = getToken(format.end)
    if (format.callStart) this.callStart = getToken(format.callStart)
    if (format.callEnd) this.callEnd = getToken(format.callEnd)
    if (format.thinkingEnd) this.thinkingEnd = getToken(format.thinkingEnd)
  }

  async *chat({
    messages,
    tools,
    options: { maxTokens = DEFAULT_MAX_TOKENS, thinking = true, ...sampling } = {},
    signal,
  }: ChatRequest): AsyncGenerator<ChatChunk, void> {
    // without thinking: it ends right after its start, as with enable_thinking=False in the chat template
    const prefill = !thinking && this.thinkingEnd !== undefined ? [this.thinkingEnd] : []
    const prompt = [...this.encodePrompt(messages, tools), ...prefill]
    const space = this.contextLength - prompt.length
    if (space <= 0) {
      if (this.isCompletion) {
        const maxLength = this.contextLength - 1
        throw new Error(`the text is too long (${prompt.length} of max. ${maxLength} tokens)`)
      }
      throw new Error(`context is full (${prompt.length} of ${this.contextLength} tokens)`)
    }
    const cachedTokens = this.model.countCached(prompt)
    const start = performance.now()
    let [firstTokenTime, lastTokenTime] = [start, start]

    const tokens: number[] = []
    const decoder = new StreamDecoder(this.codec)
    const texts = { thinking: "", text: "" }
    let phase: Phase = this.thinkingEnd === undefined || prefill.length ? "text" : "thinking"
    const limit = Math.min(maxTokens, space)
    for await (const token of this.model.generate(prompt, {
      ...sampling,
      maxTokens: limit,
      signal,
      // the next turn continues after the question: without the thinking of this one
      keepPrompt: this.thinkingEnd !== undefined && messages.at(-1)?.role === "user",
    })) {
      tokens.push(token)
      lastTokenTime = performance.now()
      if (tokens.length === 1) firstTokenTime = lastTokenTime
      if (token === this.endToken) break
      let next: Phase = phase
      if (phase === "thinking") {
        if (token === this.thinkingEnd) next = "text"
      } else if (token === this.callStart) next = "toolCall"
      else if (token === this.callEnd) next = "text"
      const isText = next === phase && token !== this.callEnd && phase !== "toolCall"
      if (phase !== "toolCall") {
        const text = isText ? decoder.push(token) : decoder.flush()
        texts[phase] += text
        if (text) yield { type: phase, text }
      }
      if (next === "toolCall" && phase !== next) yield { type: "toolCallStart" }
      phase = next
    }
    const rest = decoder.flush()
    if (rest && phase !== "toolCall") {
      texts[phase] += rest
      yield { type: phase, text: rest }
    }

    const output = this.codec.decode(tokens)
    const isFinished = tokens.at(-1) === this.endToken
    const { calls, error } = isFinished
      ? this.parseAnswer(tokens, phase, tools)
      : { calls: [], error: undefined }
    const message: AssistantMessage = { role: "assistant", content: texts.text.trim() }
    if (texts.thinking.trim()) message.thinking = texts.thinking.trim()
    if (calls.length) message.toolCalls = calls
    const answer = [...prefill, ...tokens] // everything after answerStart
    this.generated.set(message, isFinished ? answer : [...answer, this.endToken])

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

  private parseAnswer(tokens: number[], phase: Phase, tools?: ToolDef[]) {
    if (phase === "thinking") return { calls: [], error: "no answer after the thinking" }
    // not the calls that the model has only thought about
    const start = this.thinkingEnd === undefined ? 0 : tokens.indexOf(this.thinkingEnd) + 1
    return this.format.parseToolCalls(this.codec.decode(tokens.slice(start)), tools)
  }

  private encodePrompt(allMessages: Message[], tools?: ToolDef[]) {
    const { renderSystem, renderMessage, answerStart, thinkingEnd } = this.format
    const messages = this.isCompletion ? allMessages.slice(-1) : allMessages
    const lastQuestion = messages.findLastIndex((m) => m.role === "user")
    const [first] = messages
    const systemPrompt = first?.role === "system" ? first.content : undefined
    const tokens: number[] = []
    let text = renderSystem(systemPrompt, tools) // not encoded yet
    for (const [i, message] of messages.entries()) {
      if (i === 0 && message.role === "system") continue
      const isCurrentTurn = i > lastQuestion
      const generated = this.generated.get(message)
      if (generated && (isCurrentTurn || !thinkingEnd)) {
        tokens.push(...this.codec.encode(text + answerStart), ...generated)
        text = "\n"
      } else text += renderMessage(message, isCurrentTurn)
    }
    tokens.push(...this.codec.encode(text + answerStart))
    return tokens
  }
}
