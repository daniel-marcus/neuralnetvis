import { toPythonJson } from "./json"
import { ToolOutput } from "./tool-output"
import type {
  AgentEvent,
  ChatBackend,
  ChatRequest,
  ChatResult,
  Message,
  Tool,
  ToolCall,
} from "./types"

interface AgentRequest extends Omit<ChatRequest, "tools"> {
  tools?: Tool[]
  maxSteps?: number // generations per request
}

/**
 * Answers the last message: generates until there are no more tool calls (generate -> run tools -> repeat).
 * The messages of the "generation" and "toolResult" events continue the history: append them as they are (no
 * copies), so that the backend recognizes its own answers.
 */
export async function* runAgent(
  backend: ChatBackend,
  { messages, tools = [], options, signal, maxSteps = 10 }: AgentRequest,
): AsyncGenerator<AgentEvent, void> {
  const history: Message[] = [...messages]
  for (let step = 0; step < maxSteps; step++) {
    let result: ChatResult | undefined
    try {
      for await (const chunk of backend.chat({ messages: [...history], tools, options, signal })) {
        if (chunk.type === "done") result = chunk.result
        else yield chunk
      }
    } catch (e) {
      if (!signal?.aborted) yield { type: "error", message: getErrorMessage(e) } // e.g. fetch: AbortError
      return
    }
    if (!result) {
      if (!signal?.aborted) yield { type: "error", message: "no answer" }
      return
    }
    yield { type: "generation", result }
    history.push(result.message)

    const error = getResultError(result)
    if (error) yield { type: "error", message: error }
    const { toolCalls = [] } = result.message
    if (error || signal?.aborted || !toolCalls.length) return

    for (const call of toolCalls) {
      yield { type: "toolCall", call }
      const start = performance.now()
      const { content, diff, isError } = await runTool(call, tools, signal)
      const message = { role: "tool", name: call.name, content } as const
      history.push(message)
      yield { type: "toolResult", call, message, diff, isError, ms: performance.now() - start }
    }
    if (signal?.aborted) return
  }
  yield { type: "error", message: `no answer after ${maxSteps} steps` }
}

function getResultError({ error, finishReason, stats }: ChatResult) {
  if (error) return error
  if (finishReason === "length") return `answer cut off after ${stats.outputTokens} tokens`
  if (finishReason === "context") return "answer cut off: context is full"
}

// errors go back to the model as the result
async function runTool({ name, args }: ToolCall, tools: Tool[], signal?: AbortSignal) {
  try {
    if (signal?.aborted) throw new Error("interrupted") // during a previous call of the same answer
    const tool = tools.find((t) => t.name === name)
    if (!tool) throw new Error(`unknown tool: ${name}`)
    const output = await tool.run(args, signal)
    const { result, diff } = output instanceof ToolOutput ? output : new ToolOutput(output)
    const content = typeof result === "string" ? result : toPythonJson(result)
    return { content, diff, isError: false }
  } catch (e) {
    return { content: toPythonJson({ error: getErrorMessage(e) }), isError: true }
  }
}

const getErrorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e))
