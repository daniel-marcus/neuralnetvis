import { checkCloudAccess } from "../permissions"
import type {
  AssistantMessage,
  ChatBackend,
  ChatChunk,
  ChatRequest,
  ChatResult,
  Message,
  ToolCall,
  ToolDef,
} from "../types"

// Models of a local Ollama server, see https://docs.ollama.com/api

export const OLLAMA_URL = "http://localhost:11434"

// For the whole chat. Less than most models could handle: a longer context needs more memory
const MAX_CONTEXT_LENGTH = 16384

const CHARS_PER_TOKEN = 4 // rough guess, until the first answer

// Ollama sends nothing while the model writes a tool call, only the complete one. Otherwise the tokens arrive
// steadily: a longer pause is most likely a tool call
const TOOL_CALL_PAUSE_MS = 1500

export interface OllamaModel {
  name: string // incl. tag
  isRemote: boolean // runs in Ollama's cloud
}

interface ModelList {
  models?: { name: string; remote_host?: string; capabilities?: string[] }[]
}

interface ModelInfo {
  remote_host?: string
  capabilities?: string[]
  model_info?: Record<string, unknown>
}

interface ResponseChunk {
  message?: {
    content?: string
    thinking?: string
    tool_calls?: { function: { name: string; arguments?: Record<string, unknown> } }[]
  }
  error?: string
  // only in the last one, durations in ns
  done?: boolean
  done_reason?: string
  prompt_eval_count?: number
  prompt_eval_cached_count?: number
  eval_count?: number
  eval_duration?: number
}

export async function listOllamaModels(signal?: AbortSignal): Promise<OllamaModel[]> {
  const { models = [] } = (await (await request("/api/tags", { signal })).json()) as ModelList
  return models
    .filter((m) => !m.capabilities || m.capabilities.includes("completion")) // no embedding models
    .map((m) => ({ name: m.name, isRemote: !!m.remote_host || isCloudName(m.name) }))
}

// e.g. gpt-oss:120b-cloud
const isCloudName = (name: string) => /[:-]cloud$/.test(name)

export async function loadOllamaBackend(name: string, signal?: AbortSignal) {
  const res = await request("/api/show", { body: { model: name }, signal })
  const { capabilities = [], model_info = {}, remote_host } = (await res.json()) as ModelInfo
  const length = Object.entries(model_info).find(([key]) => key.endsWith(".context_length"))?.[1]
  return new OllamaBackend({
    name,
    contextLength: Math.min(Number(length) || MAX_CONTEXT_LENGTH, MAX_CONTEXT_LENGTH),
    supportsTools: capabilities.includes("tools"),
    isRemote: !!remote_host || isCloudName(name),
  })
}

interface OllamaOptions {
  name: string
  contextLength: number
  supportsTools: boolean
  isRemote?: boolean // asks before it gets files of the user
}

export class OllamaBackend implements ChatBackend {
  name: string
  contextLength: number
  readonly supportsTools: boolean
  private readonly isRemote: boolean
  private tokensPerChar = 1 / CHARS_PER_TOKEN // of the last prompt

  constructor({ name, contextLength, supportsTools, isRemote = false }: OllamaOptions) {
    this.name = name
    this.contextLength = contextLength
    this.supportsTools = supportsTools
    this.isRemote = isRemote
  }

  async *chat({
    messages,
    tools = [],
    options = {},
    signal,
  }: ChatRequest): AsyncGenerator<ChatChunk, void> {
    const { maxTokens = Infinity, temperature, topP, repetitionPenalty } = options
    const usedTools = this.supportsTools ? tools : [] // an error otherwise
    // Not all of Ollama's runners respect num_ctx (MLX doesn't), and the prompt is only counted with the answer:
    // limit the answer to the estimated space
    const promptChars = countChars(messages, usedTools)
    const promptEstimate = Math.ceil(promptChars * this.tokensPerChar)
    const space = this.contextLength - promptEstimate
    if (space <= 0) {
      throw new Error(`context is full (about ${promptEstimate} of ${this.contextLength} tokens)`)
    }
    const body = {
      model: this.name,
      messages: messages.map(toOllamaMessage),
      tools: usedTools.length ? usedTools.map((t) => toOllamaTool(t)) : undefined,
      // otherwise the default of the model: true is an error for models that can't think
      think: options.thinking === false ? false : undefined,
      // errors instead of dropping the oldest messages
      truncate: false,
      shift: false,
      options: {
        num_ctx: this.contextLength,
        num_predict: Math.min(maxTokens, space),
        temperature,
        top_p: topP,
        repeat_penalty: repetitionPenalty,
      },
    }

    let start = 0
    let firstTokenMs: number | undefined
    let [content, thinking, numChunks] = ["", "", 0]
    const toolCalls: ToolCall[] = []
    let last: ResponseChunk | undefined
    try {
      if (this.isRemote) await checkCloudAccess(this.name, signal) // each time: files can be added in between
      start = performance.now()
      const res = await request("/api/chat", { body, signal })
      for await (const chunk of withPauses(readLines(res), TOOL_CALL_PAUSE_MS)) {
        if (!chunk) {
          // before the first token: loading the model or computing the prompt
          if (numChunks && usedTools.length) yield { type: "toolCallStart" }
          continue
        }
        if (chunk.error) throw new Error(chunk.error)
        const { message } = chunk
        if (message?.thinking || message?.content || message?.tool_calls?.length) {
          firstTokenMs ??= performance.now() - start
          numChunks++
        }
        if (message?.thinking) {
          thinking += message.thinking
          yield { type: "thinking", text: message.thinking }
        }
        if (message?.content) {
          content += message.content
          yield { type: "text", text: message.content }
        }
        for (const { function: f } of message?.tool_calls ?? []) {
          toolCalls.push({ name: f.name, args: f.arguments ?? {} })
        }
        if (chunk.done) last = chunk
      }
    } catch (e) {
      if (!signal?.aborted) throw e
    }
    if (!last && !signal?.aborted) throw new Error("Ollama's answer ended unexpectedly")

    const promptTokens = last?.prompt_eval_count
    if (promptTokens) this.tokensPerChar = promptTokens / promptChars
    const outputTokens = last?.eval_count ?? numChunks // aborted: about one token per chunk
    const finishReason = getFinishReason(last, maxTokens)
    const message: AssistantMessage = { role: "assistant", content: content.trim() }
    if (thinking.trim()) message.thinking = thinking.trim()
    if (toolCalls.length && finishReason === "stop") message.toolCalls = toolCalls
    const result: ChatResult = {
      message,
      finishReason,
      stats: {
        promptTokens: promptTokens ?? promptEstimate,
        cachedTokens: last?.prompt_eval_cached_count,
        outputTokens,
        firstTokenMs,
        tokensPerSec: last?.eval_duration ? outputTokens / (last.eval_duration / 1e9) : undefined,
      },
    }
    yield { type: "done", result }
  }
}

function getFinishReason(last: ResponseChunk | undefined, maxTokens: number) {
  if (!last) return "aborted"
  if (last.done_reason !== "length") return "stop"
  return (last.eval_count ?? 0) >= maxTokens ? "length" : "context"
}

// as far as it is part of the prompt: chat templates drop the thinking of earlier turns
function countChars(messages: Message[], tools: ToolDef[]) {
  const turnStart = messages.findLastIndex((m) => m.role === "user")
  const counts = messages.map((m, i) => {
    if (m.role !== "assistant") return m.content.length
    const calls = m.toolCalls ? JSON.stringify(m.toolCalls).length : 0
    return m.content.length + calls + (i > turnStart ? (m.thinking?.length ?? 0) : 0)
  })
  const toolChars = tools.length ? JSON.stringify(tools.map(toOllamaTool)).length : 0
  return Math.max(
    counts.reduce((total, n) => total + n, toolChars),
    1,
  )
}

function toOllamaMessage(message: Message) {
  if (message.role === "tool") {
    return { role: "tool", tool_name: message.name, content: message.content }
  }
  if (message.role !== "assistant") return message
  const { role, content, thinking, toolCalls } = message
  const tool_calls = toolCalls?.map(({ name, args }) => ({ function: { name, arguments: args } }))
  return { role, content, thinking, tool_calls }
}

const toOllamaTool = ({ name, description, parameters }: ToolDef) => ({
  type: "function",
  function: { name, description, parameters },
})

async function request(path: string, { body, signal }: { body?: object; signal?: AbortSignal }) {
  let res: Response
  try {
    res = await fetch(OLLAMA_URL + path, {
      method: body ? "POST" : "GET",
      headers: body && { "Content-Type": "application/json" },
      body: body && JSON.stringify(body),
      signal,
    })
  } catch (e) {
    if (signal?.aborted) throw e
    throw new Error(getConnectionError(), { cause: e })
  }
  if (res.ok) return res
  const { error } = (await res.json().catch(() => ({}))) as { error?: string }
  throw new Error(error ?? `Ollama answered with status ${res.status}`)
}

// the browser doesn't tell whether the server is offline or doesn't allow the page (CORS)
function getConnectionError() {
  const { origin, hostname } = globalThis.location ?? {}
  const isAllowed = !origin || ["localhost", "127.0.0.1"].includes(hostname) // by default
  const hint = isAllowed ? "" : ` And does it allow this page (OLLAMA_ORIGINS=${origin})?`
  return `can't connect to Ollama at ${OLLAMA_URL}, is it running?${hint}`
}

// also yields undefined (once) if the next item takes longer than the given time
async function* withPauses<T>(items: AsyncGenerator<T, void>, ms: number) {
  try {
    for (;;) {
      const next = items.next()
      let timer: ReturnType<typeof setTimeout> | undefined
      const pause = new Promise<undefined>((resolve) => {
        timer = setTimeout(() => resolve(undefined), ms)
      })
      try {
        if (!(await Promise.race([next, pause]))) yield undefined
      } finally {
        clearTimeout(timer)
      }
      const { done, value } = await next
      if (done) return
      yield value
    }
  } finally {
    void items.return()
  }
}

// a JSON object per line
async function* readLines(res: Response): AsyncGenerator<ResponseChunk, void> {
  if (!res.body) return
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let rest = ""
  try {
    for (;;) {
      const { done, value } = await reader.read()
      rest += done ? decoder.decode() : decoder.decode(value, { stream: true })
      const lines = rest.split("\n")
      rest = done ? "" : lines.pop()!
      for (const line of lines) if (line.trim()) yield JSON.parse(line) as ResponseChunk
      if (done) return
    }
  } finally {
    reader.cancel().catch(() => {}) // stops the generation, if the answer isn't read to the end
  }
}
