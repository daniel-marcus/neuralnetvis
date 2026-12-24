import type { Mention } from "./attachments"
import type { DiffHunk } from "./diff"
import type { AgentEvent, ChatResult, ToolCall } from "./types"

// A request of the user with everything that happened to answer it, built from the events of runAgent

export interface ToolRun {
  call: ToolCall
  result?: string // undefined: still running
  diff?: DiffHunk[] // of a changed file
  isError?: boolean
  ms?: number
}

type Phase = "thinking" | "text" | "toolCall" // what the model is writing

export interface Step {
  text: string // streamed
  thinking?: string // streamed
  phase?: Phase // undefined: no token yet
  result?: ChatResult // undefined: still generating
  toolRuns: ToolRun[]
}

export interface Turn {
  prompt: string
  mentions?: Mention[] // of files in the prompt, as they existed when it was sent
  steps: Step[]
  error?: string
  isRunning: boolean
}

export const createTurn = (prompt: string, mentions?: Mention[]): Turn => ({
  prompt,
  mentions,
  steps: [],
  isRunning: true,
})

export function reduceTurn(turn: Turn, event: AgentEvent): Turn {
  if (event.type === "error") return { ...turn, error: event.message }
  if (event.type === "retry") return turn // the error is part of the step's result
  const last = turn.steps.at(-1)
  // the parts of an answer start a new step after a finished one
  const isToolEvent = event.type === "toolCall" || event.type === "toolResult"
  const isNew = !last || (!!last.result && !isToolEvent)
  const step: Step = isNew ? { text: "", toolRuns: [] } : last
  const steps = isNew ? turn.steps : turn.steps.slice(0, -1)
  return { ...turn, steps: [...steps, reduceStep(step, event)] }
}

function reduceStep(step: Step, event: Exclude<AgentEvent, { type: "error" | "retry" }>): Step {
  const { toolRuns } = step
  if (event.type === "text") return { ...step, text: step.text + event.text, phase: "text" }
  if (event.type === "thinking") {
    return { ...step, thinking: (step.thinking ?? "") + event.text, phase: "thinking" }
  }
  if (event.type === "toolCallStart") return { ...step, phase: "toolCall" }
  if (event.type === "generation") {
    const { content, thinking } = event.result.message
    return { ...step, text: content, thinking, result: event.result }
  }
  if (event.type === "toolCall") return { ...step, toolRuns: [...toolRuns, { call: event.call }] }
  const { call, message, diff, isError, ms } = event
  const run: ToolRun = { call, result: message.content, diff, isError, ms }
  return { ...step, toolRuns: toolRuns.map((r) => (r.call === call ? run : r)) }
}

const ACTIVITIES: Record<Phase, string> = {
  thinking: "Thinking",
  text: "Answering",
  toolCall: "Writing tool call",
}

// of a running turn
export function getActivity({ steps }: Turn) {
  const last = steps.at(-1)
  const toolRun = last?.toolRuns.find((r) => r.result === undefined)
  if (toolRun) {
    const { name } = toolRun.call
    return name === "ask_user" ? "Waiting for your answer" : `Running ${name}`
  }
  if (!last?.phase || last.result) return "Waiting for the first token"
  return ACTIVITIES[last.phase]
}

export function getTurnStats({ steps }: Turn) {
  const stats = steps.flatMap((s) => s.result?.stats ?? [])
  const outputTokens = stats.reduce((total, s) => total + s.outputTokens, 0)
  // the time per token of all steps, without the prompts
  const timed = stats.filter((s) => s.tokensPerSec)
  const numTimed = timed.reduce((total, s) => total + s.outputTokens - 1, 0)
  const seconds = timed.reduce((total, s) => total + (s.outputTokens - 1) / s.tokensPerSec!, 0)
  return {
    numSteps: steps.length,
    numToolCalls: steps.reduce((total, s) => total + s.toolRuns.length, 0),
    outputTokens,
    tokensPerSec: seconds > 0 ? numTimed / seconds : undefined,
  }
}

// splits the prompt into what was already in the context after the previous step and what is new or has changed
// (e.g. without the thinking of the previous turn)
export function splitPrompt(prompt: string, previous?: ChatResult) {
  const known = previous?.raw ? previous.raw.prompt + previous.raw.output : ""
  let start = 0
  while (start < known.length && known[start] === prompt[start]) start++
  return { known: prompt.slice(0, start), added: prompt.slice(start) }
}
