import type { Message, ToolCall } from "@/agent/types"

// context lengths
export const LARGE = 16384
export const SMALL = 4096

export interface Outcome {
  answer: string // to the last prompt
  files: Record<string, string>
  toolCalls: ToolCall[] // of all turns
}

// One variant of a task
export interface TaskCase {
  files: Record<string, string>
  prompts: string[] // one per turn
  check: (outcome: Outcome) => string | undefined // why it failed
  solution: Partial<Outcome> // passes the check, only for the tests. files: only the changed ones
}

export interface EvalTask {
  name: string
  isLong?: boolean // not by default
  contexts: number[] // context lengths to run it with
  tools?: string[] // default: the active ones of the app that work offline
  create: (seed: number) => TaskCase // the same seed always gives the same variant
}

export interface RunStats {
  steps: number
  toolCalls: number
  toolErrors: number
  retries: number
  promptTokens: number // of all steps
  cachedTokens: number // of promptTokens
  outputTokens: number
  peakTokens: number // largest context after a step
  ms: number
}

export interface EvalRun {
  task: string
  context: number
  seed: number
  failure?: string // undefined: passed
  errors: string[] // of the turns, e.g. a full context
  stats: RunStats
  messages: Message[] // to look into failures
}

export interface EvalResults {
  createdAt: string
  commit: string // with "-dirty" for uncommitted changes
  model: string
  options: Record<string, unknown>
  runs: EvalRun[]
}
