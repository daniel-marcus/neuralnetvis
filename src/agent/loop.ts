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
  ToolMessage,
} from "./types"

const MAX_STEPS = 20 // e.g. to find something in a codebase
const MAX_RETRIES = 2 // in a row, after invalid answers
const MAX_ERROR_CHARS = 400 // for the model: a malformed call can contain a whole file
const MAX_CONTEXT_USAGE = 0.75 // the rest is for the last tool results and the answer

// At the end of a tool result: the tools stay in the prompt, so that the backend can still use its cache
const LAST_STEP_NOTE =
  "(No more tool calls are possible. Answer now with what you have found so far and say what is missing.)"

const RETRY_NOTE =
  "(Your last answer was invalid and no tool was called. Try again: write the complete tool call in the correct format, or answer without one.)"

interface AgentRequest extends Omit<ChatRequest, "tools"> {
  tools?: Tool[]
  maxSteps?: number // generations per request
}

/**
 * Answers the last message: generates until there are no more tool calls (generate -> run tools -> repeat).
 * The messages of the "generation", "toolResult" and "retry" events continue the history: append them as they are
 * (no copies), so that the backend recognizes its own answers.
 * After an invalid answer, e.g. a malformed tool call, the model gets the error and can try again.
 * Before the last step, or if the context is almost full, the model is told to answer without more tool calls.
 */
export async function* runAgent(
  backend: ChatBackend,
  { messages, tools = [], options, signal, maxSteps = MAX_STEPS }: AgentRequest,
): AsyncGenerator<AgentEvent, void> {
  const history: Message[] = [...messages]
  let retries = 0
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

    const isLastNext = step === maxSteps - 2 || isAlmostFull(result, backend.contextLength)
    const canRetry = retries < MAX_RETRIES && step < maxSteps - 1 && !signal?.aborted
    if (result.error && canRetry) {
      retries++
      const message = createRetryMessage(result.error, isLastNext ? LAST_STEP_NOTE : RETRY_NOTE)
      history.push(message)
      yield { type: "retry", message }
      continue
    }
    retries = 0

    const error = getResultError(result)
    if (error) yield { type: "error", message: error }
    const { toolCalls = [] } = result.message
    if (error || signal?.aborted || !toolCalls.length) return

    for (const [i, call] of toolCalls.entries()) {
      yield { type: "toolCall", call }
      const start = performance.now()
      const { content: output, diff, isError } = await runTool(call, tools, signal)
      const hasNote = isLastNext && i === toolCalls.length - 1
      const content = hasNote ? `${output}\n${LAST_STEP_NOTE}` : output
      const message = { role: "tool", name: call.name, content } as const
      history.push(message)
      yield { type: "toolResult", call, message, diff, isError, ms: performance.now() - start }
    }
    if (signal?.aborted) return
  }
  yield { type: "error", message: `no answer after ${maxSteps} steps` }
}

const isAlmostFull = ({ stats }: ChatResult, contextLength = Infinity) =>
  stats.promptTokens + stats.outputTokens > contextLength * MAX_CONTEXT_USAGE

// As a tool result, not as a message of the user: it belongs to the current turn, so that the thinking so far stays in
// the prompt and the backend can still use its cache
const createRetryMessage = (error: string, note: string): ToolMessage => ({
  role: "tool",
  name: "error",
  content: `${toPythonJson({ error: shorten(error) })}\n${note}`,
})

// the start and the end, which can have the reason
function shorten(text: string) {
  if (text.length <= MAX_ERROR_CHARS) return text
  const half = MAX_ERROR_CHARS / 2
  return `${text.slice(0, half)} ... ${text.slice(-half)}`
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
