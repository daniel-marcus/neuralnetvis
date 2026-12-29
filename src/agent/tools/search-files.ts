import { files } from "../files"
import { getDirectoryPrefix } from "./files"
import type { BuiltInTool } from "./types"

// the context of the model is small
const MAX_MATCHES = 30
const MAX_MATCHES_PER_FILE = 5
const MAX_FILES = 100 // when the lines don't fit, their lines are short
const MAX_LINE_CHARS = 160
const MAX_WORD_FILES = 8 // see searchWords
const MAX_WORD_LINES = 2 // per file
const MAX_WORD_LINE_CHARS = 1000 // longer ones are data or minified, with almost any word
const STOP_WORDS = new Set(
  "the and for are was does did how what where when which who why with from into that this there its has have can all any file files code codebase implementation implemented happen happens".split(
    " ",
  ),
)

const BATCH_SIZE = 32 // files that are read at the same time

export const searchFiles: BuiltInTool = {
  name: "search_files",
  description:
    "Find text in all files and their paths, ignores case. Use it first to find where something is or happens, before reading files. Returns the matching lines with their offset for read_file, or the files if there are too many",
  needsLargeContext: true,
  parameters: {
    type: "object",
    properties: {
      query: {
        type: "string",
        description: "Exact text or a few keywords, e.g. a function name. No regular expression",
      },
      path: { type: "string", description: "Only search this directory or file (default: all)" },
    },
    required: ["query"],
  },
  run: async ({ query, path }, signal) => {
    const text = String(query ?? "").trim()
    if (!text) throw new Error("query is missing")
    const paths = getPaths(path)
    const pattern = new RegExp(RegExp.escape(text), "i")

    const matches: FileMatch[] = []
    let unreadable = 0
    for await (const batch of readBatches(paths, signal)) {
      for (const { path: filePath, content } of batch) {
        if (content === undefined) unreadable++
        const isPath = pattern.test(filePath)
        const { count, lines } = findMatches(filePath, content ?? "", pattern)
        if (isPath || count) matches.push({ path: filePath, isPath, count, lines })
      }
    }
    const lines = matches.length ? formatMatches(matches) : await searchWords(text, paths, signal)

    const notes = [
      !lines.length && "no matches",
      unreadable && `${unreadable} files could not be searched (binary, too large or not readable)`,
    ].filter(Boolean)
    return [...lines, ...notes.map((note) => `(${note})`)].join("\n")
  },
}

interface FileMatch {
  path: string
  isPath: boolean // the path has the query
  count: number // of matching lines
  lines: string[] // the first ones, see MAX_MATCHES_PER_FILE
}

const byPath = (a: FileMatch, b: FileMatch) => Number(b.isPath) - Number(a.isPath)

// All lines or only the files, not a mix: small models (LFM3) don't use an option for it and
// miss parts of a mixed list. In the order of the paths, others confuse them too
function formatMatches(matches: FileMatch[]) {
  const sorted = matches.toSorted(byPath)
  const lines = sorted.flatMap((match) => [...(match.isPath ? [match.path] : []), ...match.lines])
  if (lines.length <= MAX_MATCHES) return lines

  const fileLines = sorted.slice(0, MAX_FILES).map(({ path, isPath, count }) => {
    const info = [isPath && "path", count > 0 && `${count} ${count === 1 ? "line" : "lines"}`]
    return `${path} (${info.filter(Boolean).join(", ")})`
  })
  const more = sorted.length - fileLines.length
  return [
    "(too many matching lines, these are the files, use a path to see their lines:)",
    ...fileLines,
    ...(more > 0 ? [`(${more} more files, use a path or a longer query)`] : []),
  ]
}

async function* readBatches(paths: string[], signal?: AbortSignal) {
  for (let i = 0; i < paths.length; i += BATCH_SIZE) {
    signal?.throwIfAborted()
    const batch = paths.slice(i, i + BATCH_SIZE)
    yield await Promise.all(
      batch.map(async (path) => ({
        path,
        content: await files.read(path).catch(() => undefined),
      })),
    )
  }
}

// Models often search for a description instead of text that is in a file. Returns the
// files with the most of its words, rare ones count more, and their best lines
async function searchWords(text: string, paths: string[], signal?: AbortSignal) {
  const words = [...new Set(text.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu))].filter(
    (word) => !STOP_WORDS.has(word),
  )
  if (!words.length) return []
  const candidates: { path: string; pathWords: string[]; found: string[]; lines: string[] }[] = []
  for await (const batch of readBatches(paths, signal)) {
    for (const { path, content = "" } of batch) {
      const pathWords = getWords(path, words)
      const { lines, words: contentWords } = findBestLines(path, content, words)
      const found = words.filter((w) => pathWords.includes(w) || contentWords.includes(w))
      if (!found.length) continue
      candidates.push({ path, pathWords, found, lines })
    }
  }
  const weights = new Map(
    words.map((word) => {
      const count = candidates.filter((c) => c.found.includes(word)).length
      return [word, Math.log(1 + paths.length / Math.max(count, 1))]
    }),
  )
  const sum = (list: string[]) => list.reduce((total, word) => total + weights.get(word)!, 0)
  const best = candidates
    .map((c) => ({ ...c, score: sum(c.found) + sum(c.pathWords) }))
    .toSorted((a, b) => b.score - a.score)
    .slice(0, MAX_WORD_FILES)
  if (!best.length) return []
  return [
    "(no exact matches, these files have the most of the words, best first:)",
    ...best.flatMap(({ path, lines }) => (lines.length ? lines : [path])),
  ]
}

function getWords(text: string, words: string[]) {
  const lowerText = text.toLowerCase()
  return words.filter((word) => lowerText.includes(word))
}

// with the most different words, in their order in the file
function findBestLines(path: string, content: string, words: string[]) {
  const pattern = new RegExp(words.map((word) => RegExp.escape(word)).join("|"), "i")
  let offset = 0
  const matches = content.split("\n").flatMap((line, i) => {
    const start = offset
    offset += line.length + 1
    if (line.length > MAX_WORD_LINE_CHARS) return []
    const found = getWords(line, words)
    return found.length ? { found, start, text: formatMatch(path, i, start, line, pattern) } : []
  })
  const lines = matches
    .toSorted((a, b) => b.found.length - a.found.length)
    .slice(0, MAX_WORD_LINES)
    .toSorted((a, b) => a.start - b.start)
    .map((match) => match.text)
  return { lines, words: [...new Set(matches.flatMap((match) => match.found))] }
}

function getPaths(path: unknown) {
  const prefix = getDirectoryPrefix(path)
  if (prefix && files.has(prefix)) return [prefix.slice(0, -1)] // a file
  const paths = files.paths().filter((p) => p.startsWith(prefix))
  if (prefix && !paths.length) throw new Error(`no such file or directory: ${path}`)
  return paths
}

function findMatches(path: string, content: string, pattern: RegExp) {
  if (!pattern.test(content)) return { count: 0, lines: [] } // most files
  const matches: string[] = []
  let count = 0
  let offset = 0
  for (const [i, line] of content.split("\n").entries()) {
    if (pattern.test(line) && ++count <= MAX_MATCHES_PER_FILE) {
      matches.push(formatMatch(path, i, offset, line, pattern))
    }
    offset += line.length + 1
  }
  if (count > MAX_MATCHES_PER_FILE) {
    matches.push(`${path}: ${count - MAX_MATCHES_PER_FILE} more lines`)
  }
  return { count, lines: matches }
}

function formatMatch(path: string, lineIdx: number, offset: number, line: string, pattern: RegExp) {
  // the part around the match, for long lines
  const column = line.search(pattern)
  const start = line.length > MAX_LINE_CHARS ? Math.max(0, column - MAX_LINE_CHARS / 4) : 0
  const excerpt = line.slice(start, start + MAX_LINE_CHARS).trim()
  return `${path}:${lineIdx + 1} (offset ${offset + start}): ${excerpt}`
}
