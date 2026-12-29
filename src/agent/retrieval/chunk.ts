// Splits documents into passages that are small enough for the context of a model

const MAX_CHUNK_CHARS = 1000
const MIN_CUT = MAX_CHUNK_CHARS / 4 // no tiny chunks, rather cut at a worse place

const HEADING = /^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$/
const FENCE = /^ {0,3}(`{3,}|~{3,})(.*)$/

export interface Chunk {
  path: string
  heading: string // with its parents: Setup > Docker, empty without one
  start: number // offset in the file
  text: string // exactly as in the file, without the heading
}

interface Section {
  headings: { level: number; title: string }[] // outermost first
  headingStart: number
  start: number // after the heading
  end: number
}

export function chunkDocument(path: string, content: string): Chunk[] {
  const sections = /\.md$/i.test(path)
    ? getSections(content)
    : [{ headings: [], headingStart: 0, start: 0, end: content.length }]
  return sections.flatMap((section, i) => {
    const titles = section.headings.map((h) => h.title)
    const heading = titles.filter(Boolean).join(" > ")
    const chunks = splitRange(content, section.start, section.end)
    const isParent = (sections[i + 1]?.headings.length ?? 0) > section.headings.length
    if (!chunks.length && heading && !isParent) {
      // only a heading, that isn't part of others
      chunks.push(...splitRange(content, section.headingStart, section.end))
    }
    return chunks.map((chunk) => ({ path, heading, ...chunk }))
  })
}

function getSections(content: string) {
  let section: Section = { headings: [], headingStart: 0, start: 0, end: 0 }
  const sections = [section]
  let fence = "" // of the current code block
  let offset = 0
  for (const line of content.split("\n")) {
    const lineStart = offset
    offset = Math.min(offset + line.length + 1, content.length)
    const [, marker, info] = line.match(FENCE) ?? []
    if (fence) {
      if (marker?.startsWith(fence) && !info.trim()) fence = ""
    } else if (marker) fence = marker
    else {
      const [, hashes, title] = line.match(HEADING) ?? []
      if (hashes) {
        section.end = lineStart
        const level = hashes.length
        const parents = section.headings.filter((h) => h.level < level)
        const headings = [...parents, { level, title: cleanTitle(title) }]
        section = { headings, headingStart: lineStart, start: offset, end: offset }
        sections.push(section)
      }
    }
  }
  section.end = content.length
  return sections
}

// without badges, only the text of links
const cleanTitle = (title: string) =>
  title
    .replace(/!\[[^\]]*\](\([^)]*\)|\[[^\]]*\])/g, "")
    .replace(/\[([^\]]*)\](\([^)]*\)|\[[^\]]*\])/g, "$1")
    .trim()

function splitRange(content: string, start: number, end: number) {
  const chunks: { start: number; text: string }[] = []
  let position = start
  while (position < end) {
    const part = content.slice(position, Math.min(position + MAX_CHUNK_CHARS, end))
    const length = position + part.length < end ? findCut(part) : part.length
    const text = part.slice(0, length)
    const blankLines = text.match(/^(?:[ \t]*\n)+/)?.[0].length ?? 0 // keeps the indentation
    const trimmed = text.slice(blankLines).trimEnd()
    if (trimmed) chunks.push({ start: position + blankLines, text: trimmed })
    position += length
  }
  return chunks
}

// after the last paragraph, line, sentence or word
function findCut(part: string) {
  for (const separator of [/\n[ \t]*\n/g, /\n/g, /[.!?]\s/g, /\s/g]) {
    const last = [...part.matchAll(separator)].at(-1)
    const cut = last ? last.index + last[0].length : 0
    if (cut >= MIN_CUT) return cut
  }
  // not within a surrogate pair
  return /[\uD800-\uDBFF]$/.test(part) ? part.length - 1 : part.length
}
