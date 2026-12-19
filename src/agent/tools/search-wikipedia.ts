import { fetchJson } from "./fetch-json"
import type { BuiltInTool } from "./types"

// https://www.mediawiki.org/wiki/API:Search, https://www.mediawiki.org/wiki/Extension:TextExtracts

const API_URL = "https://en.wikipedia.org/w/api.php"
const NUM_RESULTS = 3 // the best match isn't always the right one

// the context of the model is small
const MAX_CHARS = 1000 // of the first article
const MAX_CHARS_OTHERS = 150

interface SearchResponse {
  query?: { pages: { index: number; title: string; extract?: string }[] } // undefined: no results
}

export const searchWikipedia: BuiltInTool = {
  name: "search_wikipedia",
  description: "Look up facts about a topic, person or place on Wikipedia",
  note: "from en.wikipedia.org",
  parameters: {
    type: "object",
    properties: {
      query: { type: "string", description: "Topic or name, not a question, e.g. Marie Curie" },
    },
    required: ["query"],
  },
  run: async ({ query }, signal) => {
    if (!query) throw new Error("query is missing")
    const response = await fetchJson<SearchResponse>(
      API_URL,
      {
        action: "query",
        format: "json",
        formatversion: 2,
        origin: "*", // allows requests from any page
        generator: "search",
        gsrsearch: String(query),
        gsrlimit: NUM_RESULTS,
        // the introductions as plain text
        prop: "extracts",
        exintro: 1,
        explaintext: 1,
        exlimit: "max",
      },
      signal,
    )
    const pages = response.query?.pages ?? []
    if (!pages.length) throw new Error(`no article found for: ${query}`)
    const results = pages
      .toSorted((a, b) => a.index - b.index) // they come in the order of their ids
      .map(({ title, extract = "" }, i) => ({
        title,
        text: truncate(cleanUp(extract), i === 0 ? MAX_CHARS : MAX_CHARS_OTHERS),
      }))
    return { results }
  },
}

// removed pronunciations leave gaps: "Alexander Graham Bell ( ; born ..."
const cleanUp = (text: string) =>
  text
    .replace(/\(\s*[;,]\s*/g, "(")
    .replace(/\s*\(\s*\)/g, "")
    .replace(/\s+/g, " ")
    .trim()

// at the end of a word
const truncate = (text: string, maxChars: number) =>
  text.length > maxChars ? `${text.slice(0, maxChars + 1).replace(/\s+\S*$/, "")}...` : text
