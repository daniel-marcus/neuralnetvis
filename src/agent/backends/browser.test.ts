import { beforeAll, describe, expect, it } from "vitest"
import { BrowserBackend } from "./browser"
import { loadCodec, StreamDecoder, type TokenCodec } from "./codec"
import { ANSWER_START, lfm2Format, renderMessage, renderSystem } from "./lfm2-template"
import { parseToolCalls } from "./lfm2-tool-calls"
import reference from "../__fixtures__/lfm2-reference.json"
import type { ChatRequest, ChatResult, Message, ToolDef } from "../types"
import type { TokenModel } from "./tfjs"

let codec: TokenCodec
beforeAll(async () => {
  codec = await loadCodec(fetch("/models/lfm2.5-350m/tokenizer.json"))
})

// messages in the format of Hugging Face's chat templates
interface HFMessage {
  role: string
  content?: string
  tool_calls?: { function: { name: string; arguments: object } }[]
}
const toMessage = ({ role, content = "", tool_calls }: HFMessage) =>
  ({
    role,
    content,
    toolCalls: tool_calls?.map((c) => ({ name: c.function.name, args: c.function.arguments })),
  }) as Message

// generates the given texts, records the prompts. Cached: all tokens except the last generated one
function createBackend(answers: string[], contextLength = 2048) {
  const prompts: number[][] = []
  let cached: number[] = []
  const model: TokenModel = {
    async *generate(prompt, { maxTokens = Infinity, signal } = {}) {
      const answer = codec.encode(answers[prompts.length])
      prompts.push(prompt)
      for (const [i, token] of answer.slice(0, maxTokens).entries()) {
        if (signal?.aborted) return
        cached = [...prompt, ...answer.slice(0, i)]
        yield token
      }
    },
    countCached: (tokens) => (cached.every((t, i) => t === tokens[i]) ? cached.length : 0),
  }
  const options = { name: "LFM2.5", format: lfm2Format, contextLength }
  return { backend: new BrowserBackend(model, codec, options), prompts }
}

async function chat(
  backend: BrowserBackend,
  request: ChatRequest,
  onText?: (text: string) => void,
) {
  const texts: string[] = []
  const types: string[] = [] // of the chunks, without repetitions
  let result: ChatResult | undefined
  for await (const chunk of backend.chat(request)) {
    if (chunk.type !== types.at(-1)) types.push(chunk.type)
    if (chunk.type === "done") result = chunk.result
    else if (chunk.type !== "toolCallStart") {
      texts.push(chunk.text)
      onText?.(chunk.text)
    }
  }
  return { texts, types, ...result! }
}

const hi: Message = { role: "user", content: "Hi" }

describe("BrowserBackend (LFM2.5)", () => {
  it.each(reference.templates.map((t, i) => [i, t] as const))(
    "encodes the prompt as the Hugging Face chat template (%i)",
    async (_, { messages, tools, tokens }) => {
      const { backend, prompts } = createBackend(["<|im_end|>"])
      const { raw } = await chat(backend, {
        messages: (messages as HFMessage[]).map(toMessage),
        tools: tools.map((t) => t.function as ToolDef),
      })
      expect(prompts[0]).toEqual(tokens)
      expect(raw?.prompt).toBe(codec.decode(tokens))
    },
  )

  it("streams the text without the tool calls", async () => {
    const { backend } = createBackend([
      "One moment 👩‍🚀.<|tool_call_start|>[f(x=1)]<|tool_call_end|><|im_end|>",
    ])
    const { texts, types, message, finishReason, raw } = await chat(backend, { messages: [hi] })
    expect(types).toEqual(["text", "toolCallStart", "done"])
    expect(texts.length).toBeGreaterThan(2)
    expect(texts.join("")).toBe("One moment 👩‍🚀.")
    expect(message).toEqual({
      role: "assistant",
      content: "One moment 👩‍🚀.",
      toolCalls: [{ name: "f", args: { x: 1 } }],
    })
    expect(finishReason).toBe("stop")
    expect(raw?.output).toMatch(/^One.*<\|im_end\|>$/)
  })

  it("continues the same tokens in the next turns, starts over for another system prompt", async () => {
    const { backend, prompts } = createBackend(["Hello!<|im_end|>", "Bye!<|im_end|>", "<|im_end|>"])
    const first = await chat(backend, { messages: [hi] })
    const messages: Message[] = [hi, first.message, { role: "user", content: "Bye" }]
    const second = await chat(backend, { messages })
    expect(codec.decode(prompts[1])).toBe(
      `${codec.decode(prompts[0])}Hello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n${ANSWER_START}`,
    )
    expect(second.stats.cachedTokens).toBe(prompts[0].length + first.stats.outputTokens - 1)
    const system: Message = { role: "system", content: "Be brief." }
    const third = await chat(backend, { messages: [system, ...messages] })
    expect(third.stats.cachedTokens).toBe(0)
  })

  it("keeps the generated tokens, also if their text would be encoded in another way", async () => {
    const tokens = ["H", "e", "l", "l", "o"].flatMap((c) => codec.encode(c))
    expect(codec.encode("Hello")).not.toEqual(tokens)
    const prompts: number[][] = []
    const model: TokenModel = {
      async *generate(prompt) {
        prompts.push(prompt)
        yield* [...tokens, ...codec.encode("<|im_end|>")]
      },
      countCached: () => 0,
    }
    const options = { name: "", format: lfm2Format, contextLength: 100 }
    const backend = new BrowserBackend(model, codec, options)
    const { message } = await chat(backend, { messages: [hi] })
    expect(message.content).toBe("Hello")
    await chat(backend, { messages: [hi, message, hi] })
    expect(prompts[1].slice(prompts[0].length, prompts[0].length + 5)).toEqual(tokens)
  })

  it("returns the part of an aborted answer and continues after it", async () => {
    const { backend, prompts } = createBackend(["One two three<|im_end|>", "<|im_end|>"])
    const controller = new AbortController()
    const request = { messages: [hi], signal: controller.signal }
    const { message, finishReason } = await chat(backend, request, () => controller.abort())
    expect(finishReason).toBe("aborted")
    expect(message.content).toBe("One")
    await chat(backend, { messages: [hi, message, hi] })
    expect(codec.decode(prompts[1])).toContain(`${ANSWER_START}One<|im_end|>\n<|im_start|>user`)
  })

  it("stops at max. tokens and at the end of the context", async () => {
    const answer = "One two three four<|im_end|>"
    const promptLength = codec.encode(renderSystem() + renderMessage(hi) + ANSWER_START).length
    const limited = await chat(createBackend([answer]).backend, {
      messages: [hi],
      options: { maxTokens: 2 },
    })
    expect([limited.finishReason, limited.stats.outputTokens]).toEqual(["length", 2])
    const full = await chat(createBackend([answer], promptLength + 3).backend, { messages: [hi] })
    expect([full.finishReason, full.stats.outputTokens]).toEqual(["context", 3])
    const { backend } = createBackend([answer], promptLength)
    await expect(chat(backend, { messages: [hi] })).rejects.toThrow("context is full")
  })
})

describe("StreamDecoder", () => {
  it("gives the same text as decoding all tokens, without incomplete characters", () => {
    const text = "Grüße 👩‍🚀 aus 東京, 𝕏!"
    const tokens = codec.encode(text)
    const decoder = new StreamDecoder(codec)
    const parts = tokens.map((t) => decoder.push(t))
    expect(parts.join("") + decoder.flush()).toBe(text)
    expect(parts.some((p) => p.includes("\uFFFD"))).toBe(false)
    expect(parts).toContain("") // characters with multiple tokens
  })
})

const parse = (block: string) => parseToolCalls(`<|tool_call_start|>${block}<|tool_call_end|>`)

describe("parseToolCalls", () => {
  it("parses calls with Python literals", () => {
    const block = `[a(x='L\\'Aquila\\n', y="it's", z=-1.5e2), b.c(), d(l=[1, 'a',], o={"k": True, 'n': None})]`
    expect(parse(block)).toEqual({
      calls: [
        { name: "a", args: { x: "L'Aquila\n", y: "it's", z: -150 } },
        { name: "b.c", args: {} },
        { name: "d", args: { l: [1, "a"], o: { k: true, n: null } } },
      ],
    })
  })

  it("parses triple-quoted strings", () => {
    const code = `s = "it's"\nprint(s, '', "")\n`
    for (const quotes of ['"""', "'''"]) {
      const { calls, error } = parse(`[f(code=${quotes}${code}${quotes}, x='', y="")]`)
      expect(error).toBeUndefined()
      expect(calls).toEqual([{ name: "f", args: { code, x: "", y: "" } }])
    }
    expect(parse(`[f(code="""x")]`).error).toMatch("unterminated string")
  })

  it("parses the calls rendered by the chat template", () => {
    for (const { messages } of reference.templates) {
      for (const message of (messages as HFMessage[]).map(toMessage)) {
        const calls = (message.role === "assistant" && message.toolCalls) || []
        expect(parseToolCalls(renderMessage(message)).calls).toEqual(calls)
      }
    }
  })

  it("returns no calls for plain text", () => {
    expect(parseToolCalls("Call f(x=1) yourself")).toEqual({ calls: [] })
  })

  it.each(["[a('x')]", "[a(x=1]", "[a(x=alert(1))]", "[a(x='1)]", "[a(x=1)] b", "", "[a(x=foo)]"])(
    "returns an error for %s",
    (block) => expect(parse(block).error).toMatch("malformed tool call"),
  )
})
