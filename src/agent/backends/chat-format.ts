import type { Message, ToolCall, ToolDef } from "../types"

// Chat template and tool calls of a model, see BrowserBackend

export interface ChatFormat {
  // the start of the context: system prompt and tools
  renderSystem: (systemPrompt?: string, tools?: ToolDef[]) => string
  // isCurrentTurn: after the last message of the user
  renderMessage: (message: Message, isCurrentTurn: boolean) => string
  answerStart: string // the end of each prompt
  parseToolCalls: (output: string, tools?: ToolDef[]) => { calls: ToolCall[]; error?: string }
  // special tokens in the answer
  end: string
  callStart?: string // only for models with tools
  callEnd?: string
  // Only for models that think before the answer: answerStart starts the thinking, this token ends it.
  // The thinking of earlier turns is not part of the prompt
  thinkingEnd?: string
  // Not a chat model, it continues a text: each message starts a new one, without tools and system prompt
  isCompletion?: boolean
}
