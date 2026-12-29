import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { addUserFile } from "./attachments"
import { OllamaBackend } from "./backends/ollama"
import { files } from "./files"
import { resetPermissions } from "./permissions"
import { onQuestion, type Question } from "./questions"
import { searchWikipedia } from "./tools/search-wikipedia"

const folder = { name: "repo", files: new Map([["a.txt", async () => "a"]]) }
const response = { query: { pages: [{ index: 1, title: "A" }] } }

beforeEach(() => {
  files.clear() // shared by all test files
  resetPermissions()
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json(response)),
  )
})

afterEach(() => {
  onQuestion(undefined)
  vi.unstubAllGlobals()
  // files of the user would make tools of other test files ask for network access
  files.clear()
  resetPermissions()
})

function answerWith(answer: string) {
  const handler = vi.fn(async (_question: Question) => answer)
  onQuestion(handler)
  return handler
}

const search = async (query = "Marie Curie", lang = "en") => searchWikipedia.run({ query, lang })

describe("network access", () => {
  it("needs no permission without files of the user", async () => {
    files.write("notes.txt", "of the model")
    await search()
    expect(fetch).toHaveBeenCalledTimes(1)
  })

  it("is denied without a UI", async () => {
    files.mount(folder)
    await expect(search()).rejects.toThrow()
    expect(fetch).not.toHaveBeenCalled()
  })

  it("asks with the host and the query each time", async () => {
    await addUserFile(files, new File(["a"], "a.txt"))
    const handler = answerWith("Once")
    await search("Marie Curie", "de")
    await search("a\nb\u200b")
    expect(fetch).toHaveBeenCalledTimes(2)
    const [first, second] = handler.mock.calls.map(([question]) => question)
    expect(first.options).toEqual(["Once", "For this chat", "No"])
    expect(first.text).toContain("de.wikipedia.org")
    expect(first.text).toContain('"Marie Curie"')
    expect(second.text).toContain('"a\\nb\\u{200b}"')
  })

  it("can be allowed for the chat, in all languages", async () => {
    files.mount(folder)
    const handler = answerWith("For this chat")
    await search("a", "de")
    await search("b", "en")
    expect(handler).toHaveBeenCalledTimes(1)
    resetPermissions()
    await search()
    expect(handler).toHaveBeenCalledTimes(2)
  })

  it.each(["No", "yes, but"])("sends nothing after %j", async (answer) => {
    files.mount(folder)
    answerWith(answer)
    await expect(search()).rejects.toThrow("doesn't allow requests to en.wikipedia.org")
    expect(fetch).not.toHaveBeenCalled()
  })

  it("still asks after the folder was removed, until everything is cleared", async () => {
    files.mount(folder)
    files.mount(undefined)
    const handler = answerWith("Once")
    await search()
    expect(handler).toHaveBeenCalledTimes(1)
    files.clear()
    await search()
    expect(handler).toHaveBeenCalledTimes(1)
  })
})

describe("cloud models", () => {
  const done = { message: { content: "Hi" }, done: true, done_reason: "stop" }

  async function chat(isRemote: boolean) {
    vi.mocked(fetch).mockImplementation(async () => new Response(JSON.stringify(done)))
    const options = { name: "m:cloud", contextLength: 1000, supportsTools: true, isRemote }
    const messages = [{ role: "user" as const, content: "Hi" }]
    for await (const _ of new OllamaBackend(options).chat({ messages }));
  }

  it("get files of the user only after asking, once per chat", async () => {
    const handler = answerWith("For this chat")
    await chat(true)
    expect(handler).not.toHaveBeenCalled()
    files.mount(folder)
    await chat(false)
    expect(handler).not.toHaveBeenCalled()
    await chat(true)
    await chat(true)
    expect(handler).toHaveBeenCalledTimes(1)
    expect(handler.mock.calls[0][0].options).toEqual(["For this chat", "No"])
  })

  it("get nothing if the user declines", async () => {
    files.mount(folder)
    answerWith("No")
    await expect(chat(true)).rejects.toThrow("not sent to m:cloud")
    expect(fetch).not.toHaveBeenCalled()
  })

  it("don't get access to the network with it", async () => {
    files.mount(folder)
    const handler = answerWith("For this chat")
    await chat(true)
    vi.mocked(fetch).mockImplementation(async () => Response.json(response))
    await search()
    expect(handler).toHaveBeenCalledTimes(2)
  })
})
