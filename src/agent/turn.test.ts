import { describe, expect, it } from "vitest"
import { createTurn, getTurnStats, reduceTurn, splitPrompt, type Turn } from "./turn"
import type { AgentEvent, ChatResult, ToolCall } from "./types"

const result = (content: string, rest: Partial<ChatResult> = {}): ChatResult => ({
  message: { role: "assistant", content },
  finishReason: "stop",
  stats: { promptTokens: 10, outputTokens: 11, tokensPerSec: 20 },
  ...rest,
})
const reduce = (events: AgentEvent[], turn: Turn = createTurn("Hi")) =>
  events.reduce(reduceTurn, turn)

describe("reduceTurn", () => {
  it("collects the steps with their tool runs", () => {
    const [a, b]: ToolCall[] = [
      { name: "f", args: {} },
      { name: "f", args: {} },
    ]
    const message = { role: "tool", name: "f", content: "1" } as const
    const running = reduce([
      { type: "text", text: "Let me " },
      { type: "text", text: "see. " },
      { type: "generation", result: result("Let me see.") },
      { type: "toolCall", call: a },
      { type: "toolResult", call: a, message, isError: false, ms: 5 },
      { type: "toolCall", call: b },
    ])
    expect(running.steps).toHaveLength(1)
    expect(running.steps[0]).toMatchObject({ text: "Let me see." })
    expect(running.steps[0].toolRuns).toEqual([
      { call: a, result: "1", isError: false, ms: 5 },
      { call: b },
    ])
    const turn = reduce([{ type: "text", text: "Done" }], running)
    expect(turn.steps.map((s) => s.text)).toEqual(["Let me see.", "Done"])
    expect(getTurnStats(turn)).toMatchObject({ numSteps: 2, numToolCalls: 2, outputTokens: 11 })
  })

  it("collects the thinking of each step", () => {
    const message = { role: "assistant", content: "Hi", thinking: "A greeting" } as const
    const turn = reduce([
      { type: "thinking", text: "A " },
      { type: "thinking", text: "greeting " },
      { type: "text", text: "Hi" },
      { type: "generation", result: result("Hi", { message }) },
      { type: "thinking", text: "Next" },
    ])
    expect(turn.steps.map((s) => [s.thinking, s.text])).toEqual([
      ["A greeting", "Hi"],
      ["Next", ""],
    ])
  })

  it("adds a step without text (only tool calls) and errors", () => {
    const turn = reduce([
      { type: "generation", result: result("") },
      { type: "generation", result: result("") },
      { type: "error", message: "failed" },
    ])
    expect(turn.steps).toHaveLength(2)
    expect(turn.error).toBe("failed")
    expect(getTurnStats(turn).tokensPerSec).toBeCloseTo(20)
  })
})

describe("splitPrompt", () => {
  const previous = result("", { raw: { prompt: "abc", output: "de" } })
  it("separates the known context from the new part", () => {
    expect(splitPrompt("abcdefg", previous)).toEqual({ known: "abcde", added: "fg" })
    expect(splitPrompt("xabcdefg", previous)).toEqual({ known: "", added: "xabcdefg" })
    expect(splitPrompt("abc")).toEqual({ known: "", added: "abc" })
  })
})
