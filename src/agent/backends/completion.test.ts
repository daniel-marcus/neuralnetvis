import { describe, expect, it } from "vitest"
import { tokenizers } from "@/data/tokenizer"
import { runAgent } from "../loop"
import { BrowserBackend } from "./browser"
import { loadCodec } from "./codec"
import { gpt2Format, tinyStoriesFormat } from "./completion-format"
import type { AgentEvent, Message } from "../types"
import type { TokenModel } from "./tfjs"

async function createBackend(key: "gpt2" | "tinystories", answer: string, contextLength = 256) {
  const codec = await loadCodec(fetch(`/models/${key}/tokenizer.json`))
  const prompts: number[][] = []
  const model: TokenModel = {
    async *generate(prompt, { maxTokens } = {}) {
      prompts.push(prompt)
      yield* codec.encode(answer).slice(0, maxTokens)
    },
    countCached: () => 0,
  }
  const format = key === "gpt2" ? gpt2Format : tinyStoriesFormat
  return {
    backend: new BrowserBackend(model, codec, { name: key, format, contextLength }),
    prompts,
  }
}

async function run(backend: BrowserBackend, messages: Message[]) {
  const events: AgentEvent[] = []
  for await (const event of runAgent(backend, { messages })) events.push(event)
  const text = events.map((e) => (e.type === "text" ? e.text : "")).join("")
  const errors = events.flatMap((e) => (e.type === "error" ? [e.message] : []))
  return { text, errors }
}

const messages: Message[] = [
  { role: "system", content: "Be nice" },
  { role: "user", content: "Hello" },
  { role: "assistant", content: " world" },
  { role: "user", content: "Once upon a time" },
]

describe("BrowserBackend (completion)", () => {
  it.each([
    ["gpt2", tokenizers.Gpt2Tokenizer],
    ["tinystories", tokenizers.TinyStoriesTokenizer],
  ] as const)("continues only the last text, encoded as in the scene (%s)", async (key, T) => {
    const { backend, prompts } = await createBackend(key, " there was a cat.<|endoftext|>")
    expect(await run(backend, messages)).toEqual({ text: " there was a cat.", errors: [] })
    const tokenizer = new T()
    await tokenizer.init()
    expect(prompts).toEqual([[...tokenizer.encode("Once upon a time")]])
    expect(backend.supportsTools).toBe(false)
  })

  it("may end anywhere, but needs space for the text", async () => {
    const { backend } = await createBackend("gpt2", " there was a cat", 7)
    expect(await run(backend, messages)).toEqual({ text: " there was", errors: [] })
    const { errors } = await run(backend, [{ role: "user", content: "a b c d e f g h" }])
    expect(errors).toEqual(["the text is too long (9 of max. 6 tokens)"])
  })
})
