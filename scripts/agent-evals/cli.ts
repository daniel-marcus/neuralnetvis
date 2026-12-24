import { execFileSync } from "node:child_process"
import { mkdirSync, readFileSync, writeFileSync } from "node:fs"
import path from "node:path"
import { parseArgs } from "node:util"
import { loadOllamaBackend, OllamaBackend } from "@/agent/backends/ollama"
import { getChatOptions } from "@/store/chat"
import { createComparison, createSummary, getDifferences } from "./report"
import { runTask } from "./run-task"
import { tasks } from "./tasks"
import type { ChatBackend } from "@/agent/types"
import type { EvalResults } from "./types"

const RESULTS_DIR = "scripts/agent-evals/results"

const DEFAULT_MODEL = "lfm3:latest"

const HELP = `Evals of the agent with a local Ollama model

pnpm eval [options]

  --model <name>        default: ${DEFAULT_MODEL}
  --runs <n>            variants per task and context length (default: 5)
  --task <name>         only this task, can be repeated (default: the simple ones): ${tasks.map((t) => t.name).join(", ")}
  --long                also the long tasks, e.g. to compare context compaction
  --context <tokens>    only this context length, can be repeated (default: depends on the task)
  --no-thinking         answer right away, for models that can think
  --timeout <seconds>   per run (default: 300)
  --out <file>          results as JSON (default: a new file in ${RESULTS_DIR})
  --compare <file>      previous results to compare with
  --results <file>      show these results instead of running the tasks`

export async function main(args: string[]) {
  const { values } = parseArgs({
    args,
    options: {
      model: { type: "string", default: DEFAULT_MODEL },
      long: { type: "boolean", default: false },
      runs: { type: "string", default: "5" },
      task: { type: "string", multiple: true },
      context: { type: "string", multiple: true },
      "no-thinking": { type: "boolean" },
      timeout: { type: "string", default: "300" },
      out: { type: "string" },
      compare: { type: "string" },
      results: { type: "string" },
      help: { type: "boolean", short: "h" },
    },
  })
  if (values.help) return console.log(HELP)
  const before = values.compare ? readResults(values.compare) : undefined // fails before the runs
  let results: EvalResults
  if (values.results) results = readResults(values.results)
  else {
    results = await runAll({
      model: values.model,
      numRuns: parseNumber(values.runs, "--runs"),
      taskNames: values.task,
      long: values.long,
      contexts: values.context?.map((c) => parseNumber(c, "--context")),
      thinking: values["no-thinking"] ? false : undefined,
      timeoutMs: parseNumber(values.timeout, "--timeout") * 1000,
      out: values.out,
    })
  }
  console.log(`\n${results.model}, ${results.commit}, means per run:`)
  console.table(createSummary(results))
  if (!before) return
  console.log(`\nCompared with ${before.commit} (${before.createdAt}), only the same variants:`)
  for (const text of getDifferences(before, results)) console.warn(`Different ${text}`)
  console.table(createComparison(before, results))
}

interface RunAllOptions {
  model: string
  numRuns: number
  taskNames?: string[]
  long: boolean
  contexts?: number[]
  thinking?: false
  timeoutMs: number
  out?: string
}

async function runAll(settings: RunAllOptions) {
  const { model, numRuns, taskNames, long, timeoutMs } = settings
  const unknown = taskNames?.find((name) => !tasks.some((t) => t.name === name))
  if (unknown) throw new Error(`unknown task: ${unknown}`)
  const selected = tasks.filter((t) => (taskNames ? taskNames.includes(t.name) : long || !t.isLong))
  const contexts = settings.contexts ?? [...new Set(selected.flatMap((t) => t.contexts))]
  const { contextLength: maxContext, supportsTools } = await loadOllamaBackend(model)
  if (!supportsTools) throw new Error(`${model} doesn't support tools`)
  const tooLong = contexts.find((c) => c > maxContext)
  if (tooLong) throw new Error(`context of ${tooLong} tokens is too long, max. ${maxContext}`)

  // as in the app
  const options = getChatOptions({
    modelName: model,
    options: settings.thinking === false ? { thinking: false } : {},
  })
  const createdAt = new Date().toISOString()
  const results: EvalResults = { createdAt, commit: getCommit(), model, options, runs: [] }
  const fileName = `${createdAt.slice(0, 19)}-${model}`.replace(/[^\w.-]+/g, "-")
  const out = settings.out ?? path.join(RESULTS_DIR, `${fileName}.json`)
  mkdirSync(path.dirname(out), { recursive: true })

  // by context length: some models are loaded again when it changes
  for (const context of contexts) {
    const createBackend = () =>
      new OllamaBackend({ name: model, contextLength: context, supportsTools })
    await warmUp(createBackend())
    for (const task of selected) {
      if (!settings.contexts && !task.contexts.includes(context)) continue
      for (let seed = 0; seed < numRuns; seed++) {
        // a new one per run: it estimates the tokens of a prompt from the previous one
        const run = await runTask(createBackend(), task, { context, seed, options, timeoutMs })
        const connectionError = run.errors.find((e) => e.startsWith("can't connect to Ollama"))
        if (connectionError) throw new Error(connectionError) // no result of the agent
        results.runs.push(run)
        writeFileSync(out, JSON.stringify(results, null, 2)) // after each run, if it is interrupted
        const status = run.failure ? `failed: ${run.failure}` : "passed"
        const errors = run.errors.length ? ` [${[...new Set(run.errors)].join("; ")}]` : ""
        const seconds = Math.round(run.stats.ms / 1000)
        console.log(`${task.name} ${context} #${seed} (${seconds} s) ${status}${errors}`)
      }
    }
  }
  console.log(`\nSaved: ${out}`)
  return results
}

// loads the model, so that the first run isn't slower
async function warmUp(backend: ChatBackend) {
  const messages = [{ role: "user" as const, content: "Hi" }]
  for await (const _ of backend.chat({ messages, options: { maxTokens: 1 } }));
}

const git = (...args: string[]) => execFileSync("git", args, { encoding: "utf8" }).trim()

function getCommit() {
  return git("rev-parse", "--short", "HEAD") + (git("status", "--porcelain") ? "-dirty" : "")
}

const readResults = (file: string) => JSON.parse(readFileSync(file, "utf8")) as EvalResults

function parseNumber(text: string, name: string) {
  const value = Number(text)
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} has to be a positive integer`)
  return value
}
