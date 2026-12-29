import type { Chunk } from "./chunk"

// Keyword search: https://en.wikipedia.org/wiki/Okapi_BM25

const K1 = 1.2 // how much repeated words count
const B = 0.75 // how much long chunks are penalized
// Instead of stemming: Kündigung also finds Kündigungsfrist
const PREFIX_WEIGHT = 0.5
const MIN_PREFIX_CHARS = 4

const STOP_WORDS = new Set(
  (
    "a an and any are as at be been but by can could did do does for from had has have how i if in into is it its me my of on or our should so than that the their them then there these they this to was we were what when where which who why will with would you your " +
    "aber als am an auch auf aus bei bin bis das dass dem den der des die dies diese dieser dieses du durch ein eine einem einen einer eines er es für gibt hat haben ich ihr im in ist kann kein keine man mein meine mich mir mit nach nicht noch nur ob oder sich sie sind so über um und uns unser unsere vom von vor war warum was welche welcher welches wenn wer werden wie wieviel wir wird wo zu zum zur"
  ).split(" "),
)

export interface RankedChunk {
  chunk: Chunk
  index: number // in the given chunks
  score: number
}

/** Only chunks with at least one word of the query, best first */
export function rankChunks(query: string, chunks: Chunk[]) {
  const words = getQueryWords(query)
  // word -> chunk -> count
  const postings = new Map<string, Map<number, number>>()
  const lengths = chunks.map(({ path, heading, text }, i) => {
    const chunkWords = getWords(`${path} ${heading} ${text}`)
    for (const word of chunkWords) {
      let counts = postings.get(word)
      if (!counts) postings.set(word, (counts = new Map()))
      counts.set(i, (counts.get(i) ?? 0) + 1)
    }
    return chunkWords.length
  })
  const averageLength = lengths.reduce((sum, length) => sum + length, 0) / chunks.length

  const scores = new Map<number, number>()
  const missingWords: string[] = []
  for (const word of words) {
    const counts = countMatches(word, postings)
    if (!counts.size) missingWords.push(word)
    const rarity = Math.log(1 + (chunks.length - counts.size + 0.5) / (counts.size + 0.5))
    for (const [i, count] of counts) {
      const norm = K1 * (1 - B + (B * lengths[i]) / averageLength)
      const score = (rarity * count * (K1 + 1)) / (count + norm)
      scores.set(i, (scores.get(i) ?? 0) + score)
    }
  }
  const ranked: RankedChunk[] = [...scores]
    .map(([index, score]) => ({ chunk: chunks[index], index, score }))
    .toSorted((a, b) => b.score - a.score || a.index - b.index)
  return { ranked, missingWords }
}

// chunk -> weighted count, incl. longer words that start with the word
function countMatches(word: string, postings: Map<string, Map<number, number>>) {
  const total = new Map(postings.get(word))
  if (word.length < MIN_PREFIX_CHARS) return total
  for (const [other, counts] of postings) {
    if (other === word || !other.startsWith(word)) continue
    for (const [i, count] of counts) total.set(i, (total.get(i) ?? 0) + count * PREFIX_WEIGHT)
  }
  return total
}

function getQueryWords(query: string) {
  const words = [...new Set(getWords(query))]
  const important = words.filter((word) => !STOP_WORDS.has(word))
  return important.length ? important : words
}

// macOS may have decomposed umlauts, typed ones are composed
const getWords = (text: string) =>
  text
    .normalize("NFC")
    .toLowerCase()
    .match(/[\p{L}\p{N}]+/gu) ?? []
