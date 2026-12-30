import { afterEach, describe, expect, it } from "vitest"
import { files } from "@/agent/files"
import { onQuestion } from "@/agent/questions"
import { createComparison, createSummary } from "./report"
import { runTask } from "./run-task"
import { tasks } from "./tasks"
import type { ChatBackend, ChatResult } from "@/agent/types"
import type { EvalResults, EvalRun } from "./types"

// without a model: only that the evals measure the right thing

const cases = tasks.flatMap((task) => [0, 1, 2, 3, 4].map((seed) => [task.name, seed] as const))
const getTask = (name: string) => tasks.find((t) => t.name === name)!

describe("tasks", () => {
  it.each(cases)("%s #%i passes only with the solution", (name, seed) => {
    const { files: taskFiles, solution, check } = getTask(name).create(seed)
    expect(check({ answer: "", files: taskFiles, toolCalls: [] })).toBeTruthy()
    expect(
      check({
        answer: solution.answer ?? "",
        files: { ...taskFiles, ...solution.files },
        toolCalls: solution.toolCalls ?? [],
      }),
    ).toBeUndefined()
  })

  it.each(tasks)("$name has reproducible variants", (task) => {
    const [a, b, other] = [1, 1, 2].map((seed) => JSON.stringify(task.create(seed)))
    expect(a).toBe(b)
    expect(a).not.toBe(other)
  })
})

describe("runTask", () => {
  // shared by all test files: the state of a task would make their tools ask for network access
  afterEach(() => {
    files.clear()
    onQuestion(undefined)
  })

  const settings = { context: 4096, seed: 0, options: {}, timeoutMs: 10_000 }
  const stats = { promptTokens: 100, cachedTokens: 40, outputTokens: 10 }

  it("keeps the history across turns and sums up the stats", async () => {
    const task = getTask("recall-fact")
    const { prompts, solution } = task.create(0)
    const lengths: number[] = []
    const backend: ChatBackend = {
      name: "fake:1b",
      async *chat({ messages }) {
        lengths.push(messages.length)
        const message = { role: "assistant" as const, content: solution.answer! }
        const result: ChatResult = { message, finishReason: "stop", stats }
        yield { type: "done", result }
      },
    }
    const run = await runTask(backend, task, settings)
    expect(run.failure).toBeUndefined()
    expect(lengths).toEqual(prompts.map((_, i) => 2 * i + 1))
    expect(run.stats).toMatchObject({
      steps: prompts.length,
      promptTokens: 100 * prompts.length,
      cachedTokens: 40 * prompts.length,
      peakTokens: 110,
    })
  })

  it("fails with the errors of the backend", async () => {
    const backend: ChatBackend = {
      name: "fake:1b",
      // oxlint-disable-next-line require-yield
      async *chat() {
        throw new Error("context is full")
      },
    }
    const run = await runTask(backend, getTask("edit-many-files"), settings)
    expect(run.failure).toContain("wrong content")
    expect(run.errors).toEqual(["context is full"])
  })
})

describe("report", () => {
  const createRun = (seed: number, promptTokens: number, failure?: string): EvalRun => ({
    task: "a",
    context: 4096,
    seed,
    failure,
    errors: failure ? [failure] : [],
    messages: [],
    stats: {
      steps: 1,
      toolCalls: 0,
      toolErrors: 0,
      retries: 0,
      promptTokens,
      cachedTokens: promptTokens / 2,
      outputTokens: 10,
      peakTokens: promptTokens + 10,
      ms: 1000,
    },
  })
  const createResults = (...runs: EvalRun[]): EvalResults => ({
    createdAt: "",
    commit: "",
    model: "",
    options: {},
    runs,
  })

  it("sums up the runs of a task", () => {
    const results = createResults(createRun(0, 100), createRun(1, 300, "context is full"))
    expect(createSummary(results)).toEqual([
      expect.objectContaining({
        passed: "1/2",
        "prompt tokens": 200,
        cached: "50%",
        "peak context": 310,
        "context full": 1,
      }),
    ])
  })

  it("compares only the same variants", () => {
    const before = createResults(createRun(0, 100, "wrong"), createRun(1, 100))
    const after = createResults(createRun(0, 50), createRun(1, 100, "wrong"), createRun(2, 900))
    expect(createComparison(before, after)).toEqual([
      expect.objectContaining({
        before: "1/2",
        after: "1/2",
        fixed: 1,
        broken: 1,
        "prompt tokens": "-25%",
      }),
    ])
  })
})
