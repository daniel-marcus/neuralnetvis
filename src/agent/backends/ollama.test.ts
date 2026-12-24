import { afterEach, describe, expect, it, vi } from "vitest"
import { listOllamaModels, loadOllamaBackend, OllamaBackend } from "./ollama"
import type { ChatRequest, ChatResult, Message, ToolDef } from "../types"

const tool: ToolDef = {
  name: "get_weather",
  description: "Weather",
  parameters: { type: "object" },
}
const messages: Message[] = [{ role: "user", content: "Weather in Berlin? 🌦" }]
const done = {
  message: { content: "" },
  done: true,
  done_reason: "stop",
  prompt_eval_count: 70,
  prompt_eval_cached_count: 4,
  eval_count: 10,
  eval_duration: 5e8,
}

// answers with the lines in small parts: they also end within lines and characters
function toStream(lines: object[]) {
  const bytes = new TextEncoder().encode(lines.map((l) => JSON.stringify(l) + "\n").join(""))
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < bytes.length; i += 7) controller.enqueue(bytes.slice(i, i + 7))
      controller.close()
    },
  })
}

function mockFetch(getResponse: (init: RequestInit) => Response) {
  const mock = vi.fn(async (_url: string, init: RequestInit) => getResponse(init))
  vi.stubGlobal("fetch", mock)
  return { getBody: (i = 0) => JSON.parse(mock.mock.calls[i][1].body as string), mock }
}

const createBackend = (options = {}) =>
  new OllamaBackend({ name: "m:latest", contextLength: 1000, supportsTools: true, ...options })

async function run(backend: OllamaBackend, request: Partial<ChatRequest> = {}) {
  const texts = { text: "", thinking: "" }
  const types: string[] = [] // of the chunks, without repetitions
  let result: ChatResult | undefined
  for await (const chunk of backend.chat({ messages, ...request })) {
    if (chunk.type !== types.at(-1)) types.push(chunk.type)
    if (chunk.type === "done") result = chunk.result
    else if (chunk.type !== "toolCallStart") texts[chunk.type] += chunk.text
  }
  return { ...texts, types, result: result! }
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe("OllamaBackend", () => {
  it("streams thinking and text, returns tool calls and stats", async () => {
    const call = { function: { name: "get_weather", arguments: { city: "Berlin" } } }
    mockFetch(
      () =>
        new Response(
          toStream([
            { message: { content: "", thinking: "Let me " } },
            { message: { content: "", thinking: "see" } },
            { message: { content: "One moment 🌦" } },
            { message: { content: "", tool_calls: [call] } },
            done,
          ]),
        ),
    )
    const { text, thinking, result } = await run(createBackend(), { tools: [tool] })
    expect(text).toBe("One moment 🌦")
    expect(thinking).toBe("Let me see")
    expect(result.message).toEqual({
      role: "assistant",
      content: text,
      thinking,
      toolCalls: [{ name: "get_weather", args: { city: "Berlin" } }],
    })
    expect(result.finishReason).toBe("stop")
    expect(result.stats).toMatchObject({
      promptTokens: 70,
      cachedTokens: 4,
      outputTokens: 10,
      tokensPerSec: 20,
    })
  })

  it("takes a pause after the first token as the start of a tool call", async () => {
    vi.useFakeTimers()
    const lines = [{ message: { thinking: "Hm" } }, { message: { content: "Hi" } }, done]
    mockFetch(() => {
      const body = new ReadableStream<Uint8Array>({
        async start(controller) {
          for (const line of lines) {
            await new Promise((resolve) => setTimeout(resolve, 5000))
            controller.enqueue(new TextEncoder().encode(JSON.stringify(line) + "\n"))
          }
          controller.close()
        },
      })
      return new Response(body)
    })
    const getTypes = async (request: Partial<ChatRequest>) => {
      const answer = run(createBackend(), request)
      await vi.advanceTimersByTimeAsync(20_000)
      return (await answer).types
    }
    expect(await getTypes({ tools: [tool] })).toEqual([
      "thinking",
      "toolCallStart",
      "text",
      "toolCallStart",
      "done",
    ])
    expect(await getTypes({})).toEqual(["thinking", "text", "done"])
  })

  it("sends the history with tool calls and results", async () => {
    const { getBody } = mockFetch(() => new Response(toStream([done])))
    const toolCalls = [{ name: "get_weather", args: { city: "Berlin" } }]
    const history: Message[] = [
      ...messages,
      { role: "assistant", content: "", thinking: "Hm", toolCalls },
      { role: "tool", name: "get_weather", content: "13" },
    ]
    const options = { maxTokens: 20, temperature: 0, topP: 0.9 }
    await run(createBackend(), { messages: history, tools: [tool], options })
    expect(getBody()).toMatchObject({
      model: "m:latest",
      messages: [
        messages[0],
        {
          role: "assistant",
          content: "",
          thinking: "Hm",
          tool_calls: [{ function: { name: "get_weather", arguments: { city: "Berlin" } } }],
        },
        { role: "tool", tool_name: "get_weather", content: "13" },
      ],
      tools: [{ type: "function", function: tool }],
      options: { num_ctx: 1000, num_predict: 20, temperature: 0, top_p: 0.9 },
    })
  })

  it("only sends think to switch the thinking off", async () => {
    const { getBody } = mockFetch(() => new Response(toStream([done])))
    await run(createBackend(), { options: { thinking: false } })
    await run(createBackend(), { options: { thinking: true } })
    await run(createBackend())
    expect(getBody(0).think).toBe(false)
    expect(getBody(1)).not.toHaveProperty("think")
    expect(getBody(2)).not.toHaveProperty("think")
  })

  it("sends no tools to models that don't support them", async () => {
    const { getBody } = mockFetch(() => new Response(toStream([done])))
    await run(createBackend({ supportsTools: false }), { tools: [tool] })
    expect(getBody().tools).toBeUndefined()
  })

  it("limits the answer to the space in the context", async () => {
    const { getBody, mock } = mockFetch(
      () => new Response(toStream([{ ...done, done_reason: "length", prompt_eval_count: 500 }])),
    )
    const backend = createBackend()
    const long = [{ role: "user", content: "a".repeat(1000) }] as Message[]
    expect((await run(backend, { messages: long })).result.finishReason).toBe("context")
    expect(getBody().options.num_predict).toBe(750) // 4 characters per token
    await run(backend, { messages: long })
    expect(getBody(1).options.num_predict).toBe(500) // as counted before
    const { result } = await run(backend, { messages: long, options: { maxTokens: 10 } })
    expect(result.finishReason).toBe("length")
    const tooLong = [{ role: "user", content: "a".repeat(2000) }] as Message[]
    await expect(run(backend, { messages: tooLong })).rejects.toThrow("context is full")
    expect(mock).toHaveBeenCalledTimes(3)
  })

  it("counts thinking only for the current turn", async () => {
    const { getBody } = mockFetch(() => new Response(toStream([done])))
    const answer: Message = { role: "assistant", content: "", thinking: "a".repeat(400) }
    const user: Message = { role: "user", content: "abcd" }
    await run(createBackend(), { messages: [user, answer, user] })
    await run(createBackend(), { messages: [user, answer] })
    expect(getBody(0).options.num_predict).toBe(998)
    expect(getBody(1).options.num_predict).toBe(899)
  })

  it("returns the answer so far when aborted, without tool calls", async () => {
    const controller = new AbortController()
    mockFetch(({ signal }) => {
      const body = new ReadableStream<Uint8Array>({
        start(stream) {
          const call = { function: { name: "get_weather" } }
          const line = JSON.stringify({ message: { content: "Well", tool_calls: [call] } })
          stream.enqueue(new TextEncoder().encode(`${line}\n`))
          signal!.addEventListener("abort", () => stream.error(signal!.reason))
        },
      })
      return new Response(body)
    })
    let result: ChatResult | undefined
    for await (const chunk of createBackend().chat({ messages, signal: controller.signal })) {
      if (chunk.type === "done") result = chunk.result
      else controller.abort()
    }
    expect(result?.finishReason).toBe("aborted")
    expect(result?.message).toEqual({ role: "assistant", content: "Well" })
  })

  it("throws errors of the server, also during the answer", async () => {
    mockFetch(() => Response.json({ error: "model not found" }, { status: 404 }))
    await expect(run(createBackend())).rejects.toThrow("model not found")
    mockFetch(() => new Response(toStream([{ message: { content: "a" } }, { error: "crashed" }])))
    await expect(run(createBackend())).rejects.toThrow("crashed")
    mockFetch(() => new Response(toStream([{ message: { content: "a" } }])))
    await expect(run(createBackend())).rejects.toThrow("ended unexpectedly")
    mockFetch(() => {
      throw new TypeError("Failed to fetch")
    })
    await expect(run(createBackend())).rejects.toThrow("can't connect to Ollama")
  })
})

describe("models", () => {
  it("lists the chat models", async () => {
    mockFetch(() =>
      Response.json({
        models: [
          { name: "a:latest", capabilities: ["completion"] },
          { name: "embed:latest", capabilities: ["embedding"] },
          { name: "b:cloud", remote_host: "https://ollama.com" }, // older versions: no capabilities
        ],
      }),
    )
    expect(await listOllamaModels()).toEqual([
      { name: "a:latest", isRemote: false },
      { name: "b:cloud", isRemote: true },
    ])
  })

  it.each([
    [262144, 16384],
    [4096, 4096],
  ])("limits a context of %i tokens to %i", async (length, expected) => {
    mockFetch(() => Response.json({ model_info: { "lfm3.context_length": length } }))
    expect((await loadOllamaBackend("a:latest")).contextLength).toBe(expected)
  })
})
