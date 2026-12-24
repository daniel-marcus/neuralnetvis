import { describe, expect, it } from "vitest"
import { BrowserBackend } from "./browser"
import { lfm3Format } from "./lfm3-template"
import { parseToolCalls } from "./lfm3-tool-calls"
import reference from "../__fixtures__/lfm3-reference.json"
import type { ChatChunk, ChatRequest, Message, ToolDef } from "../types"
import type { TokenCodec } from "./codec"
import type { GenerateOptions, TokenModel } from "./tfjs"

// special tokens and single characters: tokenizer.json of LFM3 is not in the repo (17.9 MB)
const SPECIAL = /(<\|[a-z_]+\|>|<\/?(?:think|tool_call)>)/
const specialTokens: string[] = []
const codec: TokenCodec = {
  encode: (text) =>
    text.split(SPECIAL).flatMap((part) => {
      if (!SPECIAL.test(part)) return Array.from(part, (c) => c.codePointAt(0)!)
      if (!specialTokens.includes(part)) specialTokens.push(part)
      return [-1 - specialTokens.indexOf(part)]
    }),
  decode: (tokens) =>
    tokens.map((t) => (t < 0 ? specialTokens[-1 - t] : String.fromCodePoint(t))).join(""),
}

function createBackend(answers: string[]) {
  const prompts: string[] = []
  const options: GenerateOptions[] = []
  const model: TokenModel = {
    async *generate(prompt, opts = {}) {
      const answer = codec.encode(answers[prompts.length])
      prompts.push(codec.decode(prompt))
      options.push(opts)
      yield* answer
    },
    countCached: () => 0,
  }
  const backend = new BrowserBackend(model, codec, {
    name: "LFM3",
    format: lfm3Format,
    contextLength: 4096,
  })
  return { backend, prompts, options }
}

async function chat(backend: BrowserBackend, request: ChatRequest) {
  const parts: string[] = [] // "type: text", without repetitions of the type
  let last: ChatChunk | undefined
  for await (const chunk of backend.chat(request)) {
    if (chunk.type === "text" || chunk.type === "thinking") {
      if (chunk.type === last?.type) parts.push(parts.pop()! + chunk.text)
      else parts.push(`${chunk.type}: ${chunk.text}`)
    } else if (chunk.type !== "done") parts.push(chunk.type)
    last = chunk
  }
  if (last?.type !== "done") throw new Error("no result")
  return { ...last.result, parts }
}

interface HFMessage {
  role: string
  content: string
  thinking?: string
  tool_calls?: { function: { name: string; arguments: object } }[]
}
const toMessage = ({ role, content, thinking, tool_calls }: HFMessage) =>
  ({
    role,
    content,
    thinking,
    toolCalls: tool_calls?.map((c) => ({ name: c.function.name, args: c.function.arguments })),
  }) as Message

const hi: Message = { role: "user", content: "Hi" }

describe("BrowserBackend (LFM3)", () => {
  it.each(reference.prompts.map((p, i) => [i, p] as const))(
    "renders the prompt as the Hugging Face chat template (%i)",
    async (_, { messages, tools, prompt }) => {
      const { backend, prompts } = createBackend(["</think><|im_end|>"])
      await chat(backend, {
        messages: (messages as HFMessage[]).map(toMessage),
        tools: tools.map((t) => t.function as ToolDef),
      })
      expect(prompts[0]).toBe(prompt)
    },
  )

  it("streams the thinking and the text", async () => {
    const answer =
      "Let me <tool_call>see</think>\n\nOne moment.<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"
    const { parts, message, finishReason } = await chat(createBackend([answer]).backend, {
      messages: [hi],
      tools: [
        {
          name: "f",
          description: "",
          parameters: { type: "object", properties: { x: { type: "integer" } } },
        },
      ],
    })
    expect(parts).toEqual([
      "thinking: Let me <tool_call>see", // only thought about
      "text: \n\nOne moment.",
      "toolCallStart",
    ])
    expect(message).toEqual({
      role: "assistant",
      content: "One moment.",
      thinking: "Let me <tool_call>see",
      toolCalls: [{ name: "f", args: { x: 1 } }],
    })
    expect(finishReason).toBe("stop")
  })

  it("keeps the thinking within a turn, and drops it in the next ones", async () => {
    const step = "Hm\n</think>\n<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>"
    const { backend, prompts, options } = createBackend([
      step,
      "Ok</think>Done<|im_end|>",
      "</think><|im_end|>",
    ])
    const messages: Message[] = [hi]
    const first = await chat(backend, { messages })
    messages.push(first.message, { role: "tool", name: "f", content: "1" })
    const second = await chat(backend, { messages })
    expect(prompts[1].startsWith(prompts[0] + step)).toBe(true)
    messages.push(second.message, { role: "user", content: "Bye" })
    await chat(backend, { messages })
    expect(prompts[2].startsWith(prompts[0])).toBe(true) // the kept prompt
    expect(prompts[2].slice(prompts[0].length)).toBe(
      "</think><tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n" +
        "<|im_start|>tool\n<tool_response>\n1\n</tool_response><|im_end|>\n" +
        "<|im_start|>assistant\n<think></think>Done<|im_end|>\n" +
        "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>",
    )
    expect(options.map((o) => o.keepPrompt)).toEqual([true, false, true])
  })

  it("answers right away without thinking", async () => {
    const step = "One moment.<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>"
    const { backend, prompts, options } = createBackend([
      step,
      "Done<|im_end|>",
      "Hm</think>Bye<|im_end|>",
    ])
    const start = "<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    const messages: Message[] = [hi]
    const off = { thinking: false }
    const first = await chat(backend, { messages, options: off })
    expect(prompts[0]).toBe(`${start}</think>`)
    expect(options[0]).not.toHaveProperty("thinking")
    expect(first.parts).toEqual(["text: One moment.", "toolCallStart"])
    expect(first.message).toEqual({
      role: "assistant",
      content: "One moment.",
      toolCalls: [{ name: "f", args: {} }],
    })

    messages.push(first.message, { role: "tool", name: "f", content: "1" })
    const second = await chat(backend, { messages, options: off })
    const toolResult = "<|im_start|>tool\n<tool_response>\n1\n</tool_response><|im_end|>\n"
    const history = `${start}</think>${step}\n${toolResult}<|im_start|>assistant\n<think></think>`
    expect(prompts[1]).toBe(history)

    // on again: the earlier answers stay as they are
    messages.push(second.message, { role: "user", content: "Bye" })
    const third = await chat(backend, { messages })
    expect(prompts[2]).toBe(
      `${history}Done<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>`,
    )
    expect(third.message).toEqual({ role: "assistant", content: "Bye", thinking: "Hm" })
  })

  it("reports an answer that ends while thinking", async () => {
    const { error, message } = await chat(createBackend(["Hm<|im_end|>"]).backend, {
      messages: [hi],
    })
    expect(error).toBe("no answer after the thinking")
    expect(message).toEqual({ role: "assistant", content: "", thinking: "Hm" })
  })
})

const call = (params: string, name = "write_file") =>
  `<tool_call>\n<function=${name}>\n${params}</function>\n</tool_call>`
const param = (key: string, value: string) => `<parameter=${key}>\n${value}\n</parameter>\n`

describe("parseToolCalls (LFM3)", () => {
  const tools = reference.prompts.at(-1)!.tools.map((t) => t.function as ToolDef)
  const getArg = (key: string, value: string, name?: string) =>
    parseToolCalls(call(param(key, value), name), tools).calls[0].args[key]

  it("parses the calls rendered by the chat template", () => {
    let count = 0
    for (const message of (reference.prompts.at(-1)!.messages as HFMessage[]).map(toMessage)) {
      const calls = (message.role === "assistant" && message.toolCalls) || []
      expect(parseToolCalls(lfm3Format.renderMessage(message, true), tools)).toEqual({ calls })
      count += calls.length
    }
    expect(count).toBe(3)
  })

  it("keeps markup and empty lines in the values", () => {
    const content = "\n<a>\n</parameter>\n  </tool_call> <function=x>\n\n"
    const text = call(param("path", "a b.txt") + param("content", content))
    expect(parseToolCalls(text, tools).calls[0].args).toEqual({ path: "a b.txt", content })
  })

  it("converts the values with the schema of the tool", () => {
    expect(getArg("content", "12")).toBe("12")
    expect(getArg("append", "True")).toBe(true)
    expect(getArg("append", "maybe")).toBe("maybe")
    expect(getArg("size", "12", "plot")).toBe(12)
    expect(getArg("points", "[[1, 2]]", "plot")).toEqual([[1, 2]])
    expect(getArg("other", "12", "plot")).toBe("12")
    expect(getArg("x", "12", "unknown")).toBe("12")
  })

  it("returns no calls for plain text", () => {
    expect(parseToolCalls("<function=f>")).toEqual({ calls: [] })
  })

  it.each([
    "<tool_call>",
    "<tool_call>\n<function=f>\n</function>",
    "<tool_call>\n<function=f>\n<parameter=x>\n1\n</function>\n</tool_call>",
    '<tool_call>{"name": "f"}</tool_call>',
  ])("returns an error for %s", (text) => {
    expect(parseToolCalls(`${text}<|im_end|>`).error).toBe(`malformed tool call: ${text}`)
  })
})
