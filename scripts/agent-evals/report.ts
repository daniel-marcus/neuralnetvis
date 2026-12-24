import type { EvalResults, EvalRun, RunStats } from "./types"

type Row = Record<string, string | number>

/** A row per task and context length, the numbers are means per run */
export function createSummary({ runs }: EvalResults): Row[] {
  return groupRuns(runs).map(({ task, context, runs: group }) => {
    const mean = (key: keyof RunStats) =>
      group.reduce((total, r) => total + r.stats[key], 0) / group.length
    return {
      task,
      context,
      passed: formatPassed(group),
      steps: round(mean("steps")),
      "tool errors": round(mean("toolErrors")),
      retries: round(mean("retries")),
      "prompt tokens": Math.round(mean("promptTokens")),
      cached: `${Math.round((100 * mean("cachedTokens")) / (mean("promptTokens") || 1))}%`,
      "output tokens": Math.round(mean("outputTokens")),
      "peak context": Math.max(...group.map((r) => r.stats.peakTokens)),
      "context full": group.filter((r) => r.errors.some(isContextError)).length,
      seconds: round(mean("ms") / 1000),
    }
  })
}

/** Only runs that are in both results: the same seed is the same variant of a task */
export function createComparison(before: EvalResults, after: EvalResults): Row[] {
  const previous = new Map(before.runs.map((r) => [getKey(r), r]))
  const shared = after.runs.filter((r) => previous.has(getKey(r)))
  return groupRuns(shared).map(({ task, context, runs }) => {
    const old = runs.map((r) => previous.get(getKey(r))!)
    const change = (key: keyof RunStats) => {
      const [a, b] = [old, runs].map((group) => group.reduce((sum, r) => sum + r.stats[key], 0))
      if (!a) return b ? "new" : "0%"
      const percent = Math.round((100 * (b - a)) / a)
      return `${percent > 0 ? "+" : ""}${percent}%`
    }
    return {
      task,
      context,
      before: formatPassed(old),
      after: formatPassed(runs),
      fixed: runs.filter((r, i) => !r.failure && old[i].failure).length,
      broken: runs.filter((r, i) => r.failure && !old[i].failure).length,
      "prompt tokens": change("promptTokens"),
      "output tokens": change("outputTokens"),
      time: change("ms"),
    }
  })
}

/** Settings that make a comparison unfair */
export function getDifferences(before: EvalResults, after: EvalResults) {
  const keys = ["model", "options"] as const
  return keys.flatMap((key) => {
    const [a, b] = [before, after].map((r) => JSON.stringify(r[key]))
    return a === b ? [] : `${key}: ${a} -> ${b}`
  })
}

// of the backend or the server
const isContextError = (error: string) => /context/i.test(error)

const getKey = ({ task, context, seed }: EvalRun) => `${task}/${context}/${seed}`

const formatPassed = (runs: EvalRun[]) => `${runs.filter((r) => !r.failure).length}/${runs.length}`

const round = (value: number) => Math.round(value * 10) / 10

function groupRuns(runs: EvalRun[]) {
  const groups = new Map<string, Pick<EvalRun, "task" | "context"> & { runs: EvalRun[] }>()
  for (const run of runs) {
    const { task, context } = run
    const key = `${task}/${context}`
    if (!groups.has(key)) groups.set(key, { task, context, runs: [] })
    groups.get(key)!.runs.push(run)
  }
  return [...groups.values()]
}
