import { structuredPatch } from "diff"

export interface DiffLine {
  type: "context" | "add" | "remove"
  number: number // in the new file, for removed lines in the old one
  text: string
}

export type DiffHunk = DiffLine[] // changed lines with some unchanged ones around them

const CONTEXT_LINES = 3

export function createDiff(before: string, after: string): DiffHunk[] {
  const options = { context: CONTEXT_LINES }
  const texts = [endLastLine(before), endLastLine(after)] as const
  const { hunks } = structuredPatch("", "", ...texts, undefined, undefined, options)
  return hunks.map(({ lines, oldStart, newStart }) => {
    let oldNumber = oldStart
    let newNumber = newStart
    return lines.map((line): DiffLine => {
      const text = line.slice(1)
      if (line[0] === "-") return { type: "remove", number: oldNumber++, text }
      if (line[0] === "+") return { type: "add", number: newNumber++, text }
      oldNumber++
      return { type: "context", number: newNumber++, text }
    })
  })
}

// otherwise the last line counts as changed when another one is added after it
const endLastLine = (text: string) => (!text || text.endsWith("\n") ? text : `${text}\n`)
