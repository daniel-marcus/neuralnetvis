import { attachFiles } from "@/agent/attachments"
import { files } from "@/agent/files"
import { runAgent } from "@/agent/loop"
import { resetPermissions } from "@/agent/permissions"
import { onQuestion } from "@/agent/questions"
import { createTurn, getTurnStats, reduceTurn, type Turn } from "@/agent/turn"
import { getActiveTools } from "@/components/chat/active-tools"
import type { ChatBackend, ChatOptions, Message } from "@/agent/types"
import type { EvalRun, EvalTask, RunStats } from "./types"

const ONLINE_TOOLS = ["search_wikipedia", "fetch_json"] // results would change

interface RunOptions {
  context: number
  seed: number
  options: ChatOptions
  timeoutMs: number
}

/** Not in parallel: the files are shared, see FileStore */
export async function runTask(
  backend: ChatBackend,
  task: EvalTask,
  { context, seed, options, timeoutMs }: RunOptions,
): Promise<EvalRun> {
  const { files: fixtures, prompts, check } = task.create(seed)
  files.clear()
  for (const [path, content] of Object.entries(fixtures)) files.write(path, content)
  files.hasUserFiles = true // as in the app: network access has to be allowed
  resetPermissions()
  // no valid option to allow something: network access is always declined
  onQuestion(async () => "I can't answer now, decide yourself")
  const tools = getActiveTools(backend.name, {}).filter((t) =>
    task.tools ? task.tools.includes(t.name) : !ONLINE_TOOLS.includes(t.name),
  )
  const toolNames = tools.map((t) => t.name)
  const signal = AbortSignal.timeout(timeoutMs)
  const messages: Message[] = []
  const turns: Turn[] = []
  let retries = 0
  const start = performance.now()
  // the same as sendMessage in src/components/chat/session.ts: keep them in sync
  for (const prompt of prompts) {
    if (signal.aborted) break
    let turn = createTurn(prompt)
    messages.push({ role: "user", content: await attachFiles(prompt, files, toolNames) })
    const events = runAgent(backend, { messages: [...messages], tools, options, signal })
    for await (const event of events) {
      turn = reduceTurn(turn, event)
      if (event.type === "generation") messages.push(event.result.message)
      if (event.type === "toolResult" || event.type === "retry") messages.push(event.message)
      if (event.type === "retry") retries++
    }
    turns.push(turn)
  }
  const ms = performance.now() - start
  const errors = turns.flatMap((t) => t.error ?? [])
  if (signal.aborted) errors.push(`timeout after ${timeoutMs / 1000} s`)
  const lastTurn = turns.length === prompts.length ? turns.at(-1) : undefined
  const last = lastTurn?.steps.at(-1)
  // text before a tool call is no answer
  const answer = last?.result && !last.toolRuns.length ? last.text : ""
  const toolCalls = turns.flatMap((t) => t.steps.flatMap((s) => s.toolRuns.map((r) => r.call)))
  const outcome = { answer, files: Object.fromEntries(files.entries()), toolCalls }
  const failure = signal.aborted ? errors.at(-1) : check(outcome)
  const stats = { ...getStats(turns), retries, ms }
  return { task: task.name, context, seed, failure, errors, stats, messages }
}

const sum = (values: number[]) => values.reduce((total, n) => total + n, 0)

function getStats(turns: Turn[]): Omit<RunStats, "retries" | "ms"> {
  const perTurn = turns.map(getTurnStats)
  const steps = turns.flatMap((t) => t.steps)
  const results = steps.flatMap((s) => s.result?.stats ?? [])
  return {
    steps: results.length,
    toolCalls: sum(perTurn.map((s) => s.numToolCalls)),
    toolErrors: steps.flatMap((s) => s.toolRuns).filter((r) => r.isError).length,
    promptTokens: sum(results.map((s) => s.promptTokens)),
    cachedTokens: sum(results.map((s) => s.cachedTokens ?? 0)),
    outputTokens: sum(perTurn.map((s) => s.outputTokens)),
    peakTokens: Math.max(0, ...results.map((s) => s.promptTokens + s.outputTokens)),
  }
}
