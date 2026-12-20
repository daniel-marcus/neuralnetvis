import { toPythonJson } from "../json"
import { parseToolCalls } from "./lfm2-tool-calls"
import type { ChatFormat } from "./chat-format"
import type { Message, ToolCall, ToolDef } from "../types"

// Chat template of LFM2.5 with tools, as chat_template.jinja (without images and thinking), see
// ml-notebooks/lfm2_tools.py for the reference tokens

const START = "<|startoftext|>"
export const ANSWER_START = "<|im_start|>assistant\n"

// the start of the context: system prompt and tools
export function renderSystem(systemPrompt = "", tools: ToolDef[] = []) {
  const content = [systemPrompt, tools.length && renderTools(tools)].filter(Boolean).join("\n")
  return START + (content && renderMessage({ role: "system", content }))
}

export function renderMessage(message: Message) {
  const calls =
    message.role === "assistant" && message.toolCalls?.length
      ? renderToolCalls(message.toolCalls)
      : ""
  return `<|im_start|>${message.role}\n${message.content}${calls}<|im_end|>\n`
}

function renderTools(tools: ToolDef[]) {
  const schemas = tools.map(({ name, description, parameters }) =>
    toPythonJson({ type: "function", function: { name, description, parameters } }),
  )
  return `List of tools: [${schemas.join(", ")}]`
}

function renderToolCalls(calls: ToolCall[]) {
  const rendered = calls.map(({ name, args }) => {
    const argList = Object.entries(args).map(([key, value]) => `${key}=${renderArg(value)}`)
    return `${name}(${argList.join(", ")})`
  })
  return `<|tool_call_start|>[${rendered.join(", ")}]<|tool_call_end|>`
}

function renderArg(value: unknown) {
  if (typeof value === "string") {
    const escaped = value
      .replaceAll("\\", "\\\\")
      .replaceAll("'", "\\'")
      .replaceAll("\n", "\\n")
      .replaceAll("\r", "\\r")
    return `'${escaped}'`
  }
  if (value === null || value === undefined) return "None"
  if (typeof value === "boolean") return value ? "True" : "False"
  return toPythonJson(value)
}

export const lfm2Format: ChatFormat = {
  renderSystem,
  renderMessage,
  answerStart: ANSWER_START,
  parseToolCalls,
  end: "<|im_end|>",
  callStart: "<|tool_call_start|>",
  callEnd: "<|tool_call_end|>",
}
