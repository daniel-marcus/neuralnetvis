import { files } from "../files"
import { rankChunks, type RankedChunk } from "../retrieval/bm25"
import { chunkDocument, type Chunk } from "../retrieval/chunk"
import { readBatches } from "./read-batches"
import type { BuiltInTool } from "./types"

const DOCUMENT = /\.(md|txt)$/i

// the context of the model is small
const MAX_PASSAGES = 6
const MAX_CHARS = 4000 // of all passages
const MIN_SCORE = 0.4 // relative to the best passage: fewer passages if only some match well

export const searchDocs: BuiltInTool = {
  name: "search_docs",
  description:
    "Answer questions from the user's documents and notes (.md, .txt). Returns the best passages. For code or exact text, use search_files",
  group: "files",
  needsLargeContext: true,
  unavailableNote: "needs your .md or .txt files",
  // not for files of the model only: the new tool would change the prompt, which had to be computed again
  isAvailable: () => files.hasUserFiles && files.paths().some(isDocument),
  parameters: {
    type: "object",
    properties: {
      query: {
        type: "string",
        description: "Keywords, incl. synonyms, in the language of the documents",
      },
    },
    required: ["query"],
  },
  // Without an index: the files can change at any time
  run: async ({ query }, signal) => {
    const text = String(query ?? "").trim()
    if (!text) throw new Error("query is missing")
    const paths = files.paths().filter(isDocument)
    if (!paths.length) throw new Error("there are no .md or .txt files")

    const chunks: Chunk[] = []
    let unreadable = 0
    for await (const batch of readBatches(paths, signal)) {
      for (const { path, content } of batch) {
        if (content === undefined) unreadable++
        else for (const chunk of chunkDocument(path, content)) chunks.push(chunk)
      }
    }
    signal?.throwIfAborted()
    const { ranked, missingWords } = rankChunks(text, chunks)

    const notes: string[] = []
    if (!ranked.length) {
      const count = paths.length - unreadable
      notes.push(
        `no matches in ${count} ${count === 1 ? "document" : "documents"}. Try other words, or tell the user that the documents don't answer this`,
      )
    } else if (missingWords.length) {
      const words = missingWords.map((word) => `"${word}"`).join(", ")
      // synonyms are often missing, that alone is no reason to search again
      notes.push(
        `not found in any document: ${words}. If the passages don't answer the question, try other words`,
      )
    }
    if (unreadable) notes.push(`${unreadable} files could not be searched (not readable)`)
    return [...selectPassages(ranked).map(formatPassage), ...notes.map((n) => `(${n})`)].join(
      "\n\n",
    )
  },
}

const isDocument = (path: string) => DOCUMENT.test(path)

// The best ones, but in the order of the documents: others confuse small models
function selectPassages(ranked: RankedChunk[]) {
  const selected: RankedChunk[] = []
  let chars = 0
  for (const candidate of ranked.slice(0, MAX_PASSAGES)) {
    chars += candidate.chunk.text.length
    if (chars > MAX_CHARS || candidate.score < ranked[0].score * MIN_SCORE) break
    selected.push(candidate)
  }
  return selected.toSorted((a, b) => a.index - b.index).map(({ chunk }) => chunk)
}

const formatPassage = ({ path, heading, start, text }: Chunk) =>
  `${path}${heading && ` > ${heading}`} (offset ${start}):\n${text}`
