import { fetchJson } from "./fetch-json"
import type { BuiltInTool } from "./types"

// https://www.mediawiki.org/wiki/API:Search, https://www.mediawiki.org/wiki/Extension:TextExtracts

const getApiUrl = (lang: string) => `https://${lang}.wikipedia.org/w/api.php`
// language codes of the editions, e.g. de, pt-br, zh-min-nan, simple. The check keeps the host a wikipedia.org one
const LANG_PATTERN = /^[a-z]{2,8}(-[a-z]{1,8})*$/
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
  note: "from wikipedia.org",
  parameters: {
    type: "object",
    properties: {
      query: { type: "string", description: "Topic or name, not a question, e.g. Marie Curie" },
      lang: {
        type: "string",
        description:
          "Language code of the Wikipedia to search: the language the user writes in, e.g. en for English, de for German",
      },
    },
    required: ["query", "lang"], // small models leave out optional parameters
  },
  run: async ({ query, lang }, signal) => {
    if (!query) throw new Error("query is missing")
    const code = String(lang || "en")
      .trim()
      .toLowerCase() // small models fill in "" at times
    if (!LANG_PATTERN.test(code)) throw new Error(`unknown language: ${lang}`)
    const response = await fetchJson<SearchResponse>(
      getApiUrl(code),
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
      { service: "wikipedia.org", query: String(query), signal },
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
