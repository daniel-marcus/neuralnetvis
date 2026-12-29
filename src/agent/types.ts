// Agent core: no imports from the store, scenes or React

import type { DiffHunk } from "./diff"

export interface ToolCall {
  name: string
  args: Record<string, unknown>
}

export interface AssistantMessage {
  role: "assistant"
  content: string // without tool calls
  thinking?: string // before the answer, if the model does so
  toolCalls?: ToolCall[]
}

export interface ToolMessage {
  role: "tool"
  name: string // of the tool
  content: string
}

export type Message = { role: "system" | "user"; content: string } | AssistantMessage | ToolMessage

export interface ToolDef {
  name: string
  description: string
  parameters: Record<string, unknown> // JSON schema
}

export interface Tool extends ToolDef {
  // returns strings as they are, anything else as JSON, or a ToolOutput to show more to the user.
  // The signal is for tools that take longer
  run: (args: Record<string, unknown>, signal?: AbortSignal) => unknown
}

export interface ChatOptions {
  maxTokens?: number // per answer
  temperature?: number // 0: always the most likely token
  topP?: number
  repetitionPenalty?: number // > 1: tokens that are already in the context become less likely
  thinking?: boolean // false: answers right away, only for models that think before the answer
}

export interface ChatRequest {
  messages: Message[]
  tools?: ToolDef[]
  options?: ChatOptions
  signal?: AbortSignal // stops the answer, the part so far is still returned
}

export interface ChatResult {
  message: AssistantMessage
  // length: maxTokens, context: no space left
  finishReason: "stop" | "length" | "context" | "aborted"
  error?: string // e.g. a malformed tool call
  stats: {
    promptTokens: number // whole context before the answer
    cachedTokens?: number // of promptTokens: not computed again
    outputTokens: number
    firstTokenMs?: number // prompt + first token
    tokensPerSec?: number // after the first token
  }
  raw?: { prompt: string; output: string } // as seen by the model, incl. special tokens
}

export type ChatChunk =
  | { type: "text"; text: string }
  | { type: "thinking"; text: string }
  | { type: "toolCallStart" }
  | { type: "done"; result: ChatResult }

// A chat model, e.g. in the browser or behind an API. Messages instead of tokens: the chat template is up to the
// backend. Streams the answer's text (and thinking), the last chunk is the result. Tool calls are only part of the
// result: toolCallStart tells that the model is writing one, which can take a while (e.g. the content of a file)
export interface ChatBackend {
  name: string
  contextLength?: number
  supportsTools?: boolean // false: ignores them (default: true)
  isCompletion?: boolean // continues a text instead of answering: it may end anywhere
  chat: (request: ChatRequest) => AsyncGenerator<ChatChunk, void>
}

// The messages of "generation", "toolResult" and "retry" belong to the history, see runAgent
export type AgentEvent =
  | { type: "text"; text: string } // streamed part of an answer
  | { type: "thinking"; text: string } // streamed, too
  | { type: "toolCallStart" } // the model is writing a tool call
  | { type: "generation"; result: ChatResult }
  | { type: "toolCall"; call: ToolCall }
  | {
      type: "toolResult"
      call: ToolCall
      message: ToolMessage
      diff?: DiffHunk[] // not part of the message: only for the user
      isError: boolean
      ms: number
    }
  // the answer was invalid (see ChatResult.error), the message tells the model to try again
  | { type: "retry"; message: ToolMessage }
  | { type: "error"; message: string }
