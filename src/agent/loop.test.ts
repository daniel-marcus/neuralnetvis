import { describe, expect, it } from "vitest"
import { runAgent } from "./loop"
import { ToolOutput } from "./tool-output"
import type { AgentEvent, ChatBackend, ChatRequest, ChatResult, Tool, ToolCall } from "./types"

const tool: Tool = {
  name: "get_weather",
  description: "",
  parameters: {},
  run: ({ city }) => {
    if (city !== "Berlin") throw new Error("unknown city")
    return { temperature: 13 }
  },
}
const call = (city: string): ToolCall => ({ name: "get_weather", args: { city } })

type Answer = { content?: string; toolCalls?: ToolCall[] } & Partial<Omit<ChatResult, "message">>

// only messages, no tokens (as a backend behind an API), records the requests
function createBackend(answers: Answer[]) {
  const requests: ChatRequest[] = []
  const backend: ChatBackend = {
    name: "fake",
    async *chat(request) {
      const { content = "", toolCalls, ...rest } = answers[requests.length]
      requests.push(request)
      for (const text of content.split(/(?= )/)) yield { type: "text", text }
      const message = { role: "assistant", content, toolCalls } as const
      const stats = { promptTokens: 1, outputTokens: 1 }
      yield { type: "done", result: { message, finishReason: "stop", stats, ...rest } }
    },
  }
  return { backend, requests }
}

const messages = [{ role: "user", content: "Weather?" }] as const

async function run(answers: Answer[], options: { maxSteps?: number } = {}) {
  const { backend, requests } = createBackend(answers)
  const events: AgentEvent[] = []
  const request = { messages: [...messages], tools: [tool], ...options }
  for await (const e of runAgent(backend, request)) events.push(e)
  return { events, requests, last: events.at(-1) }
}

describe("runAgent", () => {
  it("stops after a tool that was interrupted", async () => {
    const controller = new AbortController()
    const slowTool: Tool = {
      ...tool,
      run: (_args, signal) =>
        new Promise((_, reject) => {
          signal!.addEventListener("abort", () => reject(new Error("interrupted")))
          controller.abort()
        }),
    }
    const { backend, requests } = createBackend([{ toolCalls: [call("Berlin")] }])
    const events: AgentEvent[] = []
    const request = { messages: [...messages], tools: [slowTool], signal: controller.signal }
    for await (const e of runAgent(backend, request)) events.push(e)
    expect(events.at(-1)).toMatchObject({
      type: "toolResult",
      isError: true,
      message: { content: '{"error": "interrupted"}' },
    })
    expect(requests).toHaveLength(1)
  })

  it("doesn't run the other calls of an answer after an abort", async () => {
    const controller = new AbortController()
    let numRuns = 0
    const abortingTool: Tool = {
      ...tool,
      run: () => {
        numRuns++
        controller.abort()
      },
    }
    const { backend } = createBackend([{ toolCalls: [call("Berlin"), call("Paris")] }])
    const events: AgentEvent[] = []
    const request = { messages: [...messages], tools: [abortingTool], signal: controller.signal }
    for await (const e of runAgent(backend, request)) events.push(e)
    expect(numRuns).toBe(1)
    const results = events.filter((e) => e.type === "toolResult") // every call still gets one
    expect(results.map((r) => r.message.content)).toEqual(["null", '{"error": "interrupted"}'])
  })

  it("runs the tools and answers with their results", async () => {
    const { events, requests } = await run([
      { toolCalls: [call("Berlin"), call("Atlantis")] },
      { content: "13 degrees." },
    ])
    expect(events.map((e) => e.type).filter((t) => t !== "text")).toEqual([
      "generation",
      "toolCall",
      "toolResult",
      "toolCall",
      "toolResult",
      "generation",
    ])
    const text = events.flatMap((e) => (e.type === "text" ? e.text : []))
    expect(text.join("")).toBe("13 degrees.")
    const results = events.filter((e) => e.type === "toolResult")
    expect(results.map((r) => r.isError)).toEqual([false, true])
    // the same message objects as in the events
    const [first] = events.filter((e) => e.type === "generation")
    expect(requests[1].messages).toHaveLength(4)
    expect(requests[1].messages[1]).toBe(first.result.message)
    expect(requests[1].messages.slice(2)).toEqual([
      { role: "tool", name: "get_weather", content: '{"temperature": 13}' },
      { role: "tool", name: "get_weather", content: '{"error": "unknown city"}' },
    ])
  })

  it("keeps the diff of a tool out of the messages", async () => {
    const diff = [[{ type: "add", number: 1, text: "a" } as const]]
    const diffTool: Tool = { ...tool, run: () => new ToolOutput({ chars: 1 }, diff) }
    const { backend, requests } = createBackend([{ toolCalls: [call("Berlin")] }, {}])
    const events: AgentEvent[] = []
    const request = { messages: [...messages], tools: [diffTool] }
    for await (const e of runAgent(backend, request)) events.push(e)
    const message = { role: "tool", name: "get_weather", content: '{"chars": 1}' }
    expect(events.find((e) => e.type === "toolResult")).toMatchObject({ message, diff })
    expect(requests[1].messages.at(-1)).toEqual(message)
  })

  it.each<[string, Answer, string]>([
    ["max. tokens", { finishReason: "length" }, "answer cut off after 1 tokens"],
    ["a full context", { finishReason: "context" }, "answer cut off: context is full"],
  ])("ends with an error for %s", async (_, answer, message) => {
    expect((await run([answer])).last).toEqual({ type: "error", message })
  })

  it("lets the model try again after a malformed call", async () => {
    const error = "malformed tool call"
    const { events, requests, last } = await run([
      { error, toolCalls: [call("Berlin")] }, // the valid part of the answer isn't run
      { toolCalls: [call("Berlin")] },
      { content: "13" },
    ])
    expect(events.filter((e) => e.type !== "text").map((e) => e.type)).toEqual([
      "generation",
      "retry",
      "generation",
      "toolCall",
      "toolResult",
      "generation",
    ])
    const retry = events.find((e) => e.type === "retry")!
    expect(requests[1].messages.at(-1)).toBe(retry.message)
    expect(retry.message.role).toBe("tool")
    expect(retry.message.content).toContain(`{"error": "${error}"}`)
    expect(retry.message.content).toContain("Try again")
    expect(last?.type).toBe("generation")
  })

  it("ends with the error after too many invalid answers in a row", async () => {
    const invalid = { error: "malformed tool call" }
    const valid = { toolCalls: [call("Berlin")] }
    const { requests, last } = await run([invalid, invalid, valid, invalid, invalid, invalid])
    expect(requests).toHaveLength(6)
    expect(last).toEqual({ type: "error", message: "malformed tool call" })
  })

  it("doesn't try again without steps left, asks for an answer before", async () => {
    const invalid = { error: "malformed tool call" }
    const { requests, last } = await run([invalid, invalid], { maxSteps: 2 })
    expect(requests[1].messages.at(-1)!.content).toContain("No more tool calls")
    expect(requests[1].messages.at(-1)!.content).not.toContain("Try again")
    expect(last).toEqual({ type: "error", message: "malformed tool call" })
  })

  it("shortens long errors for the model, keeps the reason at the end", async () => {
    const error = `malformed tool call: ${"x".repeat(5000)} (unterminated string)`
    const { requests } = await run([{ error }, {}])
    const { content } = requests[1].messages.at(-1)!
    expect(content.length).toBeLessThan(700)
    expect(content).toContain("(unterminated string)")
  })

  it("ends with an error after too many steps", async () => {
    const answer = { toolCalls: [call("Berlin")] }
    const { last, requests } = await run([answer, answer], { maxSteps: 2 })
    expect(requests).toHaveLength(2)
    expect(last).toEqual({ type: "error", message: "no answer after 2 steps" })
  })

  it("asks for an answer before the last step", async () => {
    const answer = { toolCalls: [call("Berlin"), call("Berlin")] }
    const { requests, last } = await run([answer, answer, { content: "13" }], { maxSteps: 3 })
    const results = requests[2].messages.filter((m) => m.role === "tool")
    const hasNote = results.map((m) => m.content.includes("No more tool calls"))
    expect(hasNote).toEqual([false, false, false, true])
    expect(last?.type).toBe("generation")
  })

  it("asks for an answer if the context is almost full", async () => {
    const getResult = async (promptTokens: number) => {
      const stats = { promptTokens, outputTokens: 10 }
      const { backend, requests } = createBackend([{ toolCalls: [call("Berlin")], stats }, {}])
      backend.contextLength = 1000
      for await (const _ of runAgent(backend, { messages: [...messages], tools: [tool] }));
      return requests[1].messages.at(-1)!.content
    }
    expect(await getResult(700)).toBe('{"temperature": 13}')
    expect(await getResult(800)).toContain("No more tool calls")
  })

  it("ends with the error of the backend, without one if aborted", async () => {
    const controller = new AbortController()
    const backend: ChatBackend = {
      name: "offline",
      // eslint-disable-next-line require-yield
      async *chat() {
        throw new Error("offline")
      },
    }
    const getEvents = async () => {
      const events: AgentEvent[] = []
      const request = { messages: [...messages], signal: controller.signal }
      for await (const e of runAgent(backend, request)) events.push(e)
      return events
    }
    expect(await getEvents()).toEqual([{ type: "error", message: "offline" }])
    controller.abort()
    expect(await getEvents()).toEqual([])
  })

  it("doesn't run tools after it was aborted", async () => {
    const controller = new AbortController()
    const { backend } = createBackend([{ toolCalls: [call("Berlin")] }])
    const types: string[] = []
    const request = { messages: [...messages], tools: [tool], signal: controller.signal }
    for await (const e of runAgent(backend, request)) {
      types.push(e.type)
      if (e.type === "generation") controller.abort()
    }
    expect(types.filter((t) => t !== "text")).toEqual(["generation"])
  })
})
