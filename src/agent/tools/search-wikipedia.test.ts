import { afterEach, expect, it, vi } from "vitest"
import { searchWikipedia } from "./search-wikipedia"

interface Page {
  index: number
  title: string
  extract?: string
}

afterEach(() => vi.unstubAllGlobals())

const stubPages = (pages?: Page[]) =>
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json(pages ? { query: { pages } } : { batchcomplete: true })),
  )

const search = async (query: string, lang?: string) =>
  ((await searchWikipedia.run({ query, lang })) as { results: { title: string; text: string }[] })
    .results

const requestedHost = () => new URL(vi.mocked(fetch).mock.calls[0][0] as string).host

it("returns the articles, best match first", async () => {
  stubPages([
    { index: 2, title: "B", extract: "b" },
    { index: 1, title: "A", extract: "Bell ( ; born 1847)  was\nan inventor ()." },
    { index: 3, title: "C" },
  ])
  expect(await search("bell")).toEqual([
    { title: "A", text: "Bell (born 1847) was an inventor." },
    { title: "B", text: "b" },
    { title: "C", text: "" },
  ])
})

it("shortens the texts, the first one less", async () => {
  const extract = "word ".repeat(1000)
  stubPages([
    { index: 1, title: "A", extract },
    { index: 2, title: "B", extract },
  ])
  const [first, second] = await search("a")
  expect(first.text).toMatch(/ word\.\.\.$/)
  expect(first.text.length).toBeGreaterThan(900)
  expect(first.text.length).toBeLessThanOrEqual(1003)
  expect(second.text).toMatch(/ word\.\.\.$/)
  expect(second.text.length).toBeLessThanOrEqual(153)
})

it("throws without a query or results", async () => {
  stubPages()
  await expect(searchWikipedia.run({})).rejects.toThrow("query is missing")
  expect(fetch).not.toHaveBeenCalled()
  await expect(search("zzqxv")).rejects.toThrow("no article found for: zzqxv")
})

it("searches the English Wikipedia unless another language is given", async () => {
  stubPages([{ index: 1, title: "A" }])
  await search("a")
  expect(requestedHost()).toBe("en.wikipedia.org")
  vi.mocked(fetch).mockClear()
  await search("a", "")
  expect(requestedHost()).toBe("en.wikipedia.org")
  vi.mocked(fetch).mockClear()
  await search("a", " DE ")
  expect(requestedHost()).toBe("de.wikipedia.org")
})

it("rejects invalid language codes", async () => {
  stubPages([{ index: 1, title: "A" }])
  await expect(search("a", "evil.com/x?")).rejects.toThrow("unknown language: evil.com/x?")
  await expect(search("a", "e n")).rejects.toThrow("unknown language: e n")
  expect(fetch).not.toHaveBeenCalled()
})
