import { toPythonJson } from "../json"
import { parseToolCalls } from "./lfm3-tool-calls"
import type { ChatFormat } from "./chat-format"
import type { Message, ToolCall, ToolDef } from "../types"

// Chat template of LFM3 with tools and thinking, as chat_template.jinja of
// https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit (without images), see ml-notebooks/lfm3_reference.py for the
// reference tokens

const START = "<|startoftext|>"

function renderSystem(systemPrompt = "", tools: ToolDef[] = []) {
  const content = [systemPrompt.trim(), tools.length && renderTools(tools)]
    .filter(Boolean)
    .join("\n\n")
  return START + (content && render("system", content))
}

function renderMessage(message: Message, isCurrentTurn: boolean) {
  const { role, content } = message
  if (role === "tool") return render(role, `<tool_response>\n${content}\n</tool_response>`)
  if (role !== "assistant") return render(role, content.trim())
  const thinking = isCurrentTurn ? (message.thinking ?? "") : ""
  const calls = (message.toolCalls ?? []).map(renderToolCall).join("\n\n")
  return render(role, `<think>${thinking}</think>${content}${calls}`)
}

const render = (role: string, content: string) => `<|im_start|>${role}\n${content}<|im_end|>\n`

function renderTools(tools: ToolDef[]) {
  const schemas = tools.map(({ name, description, parameters }) =>
    toPythonJson({ name, description, parameters }),
  )
  return `<tools>\n${schemas.join("\n")}\n</tools>`
}

function renderToolCall({ name, args }: ToolCall) {
  const params = Object.entries(args).map(
    ([key, value]) =>
      `<parameter=${key}>\n${typeof value === "string" ? value : toPythonJson(value)}\n</parameter>\n`,
  )
  return `<tool_call>\n<function=${name}>\n${params.join("")}</function>\n</tool_call>`
}

export const lfm3Format: ChatFormat = {
  renderSystem,
  renderMessage,
  answerStart: "<|im_start|>assistant\n<think>",
  parseToolCalls,
  end: "<|im_end|>",
  callStart: "<tool_call>",
  callEnd: "</tool_call>",
  thinkingEnd: "</think>",
}
