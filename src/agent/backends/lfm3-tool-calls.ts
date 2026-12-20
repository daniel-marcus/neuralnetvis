import type { ToolCall, ToolDef } from "../types"

// LFM3 writes tool calls as XML, the values are not escaped:
// <tool_call>
// <function=get_weather>
// <parameter=city>
// Berlin
// </parameter>
// </function>
// </tool_call>

const CALL_START = "<tool_call>"

export function parseToolCalls(text: string, tools: ToolDef[] = []) {
  const calls: ToolCall[] = []
  let pos = text.indexOf(CALL_START)
  while (pos >= 0) {
    const result = parseCall(text, pos + CALL_START.length, tools)
    if (!result) {
      const block = text.slice(pos).replace(/<\|im_end\|>$/, "")
      return { calls, error: `malformed tool call: ${block}` }
    }
    calls.push(result.call)
    pos = text.indexOf(CALL_START, result.end)
  }
  return { calls }
}

const FUNCTION_START = /\s*<function=([^>\n]+)>/y
const PARAMETER_START = /\s*<parameter=([^>\n]+)>\n?/y
// values can contain any text, e.g. code: only what is followed by the next parameter or the end of the call
const PARAMETER_END = /\n?<\/parameter>(?=\s*(?:<parameter=|<\/function>))/g
const CALL_END = /\s*<\/function>\s*<\/tool_call>/y

function parseCall(text: string, start: number, tools: ToolDef[]) {
  let pos = start
  const match = (regex: RegExp) => {
    regex.lastIndex = pos
    const result = regex.exec(text)
    if (result) pos = regex.lastIndex
    return result
  }
  const name = match(FUNCTION_START)?.[1].trim()
  if (!name) return
  const schema = tools.find((t) => t.name === name)?.parameters as ParametersSchema | undefined
  const args: Record<string, unknown> = {}
  for (;;) {
    const key = match(PARAMETER_START)?.[1].trim()
    if (!key) break
    const valueStart = pos
    const end = match(PARAMETER_END)
    if (!end) return
    args[key] = convertValue(text.slice(valueStart, end.index), schema?.properties?.[key]?.type)
  }
  if (!match(CALL_END)) return
  return { call: { name, args }, end: pos }
}

interface ParametersSchema {
  properties?: Record<string, { type?: unknown } | undefined>
}

// text unless the schema has another type. If the value doesn't fit, the tool gets the text
function convertValue(value: string, type: unknown): unknown {
  if (type === undefined || type === "string") return value
  try {
    return JSON.parse(value)
  } catch {
    const isBoolean = type === "boolean" && /^\s*(true|false)\s*$/i.test(value) // Python: True
    return isBoolean ? value.trim().toLowerCase() === "true" : value
  }
}
