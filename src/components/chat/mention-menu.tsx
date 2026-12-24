import { findMentionAt, isMentionable } from "@/agent/attachments"
import { files } from "@/agent/files"
import { getFileInfos, Hint, type Menu } from "./commands"
import type { TextRange } from "../tui"

const MAX_OPTIONS = 50 // a local folder can have thousands of files

export interface MentionMenu extends Menu {
  range: TextRange // of the input, replaced by the picked option
}

// The files for the @word at the caret, if there is something to complete
export function getMentionMenu(input: string, caret: number): MentionMenu | undefined {
  if (input.startsWith("/")) return // a command
  const mention = findMentionAt(input, caret)
  if (!mention) return
  const { start, end, path, typed } = mention
  const paths = files.paths().filter(isMentionable)
  if (paths.includes(path)) return // complete: Enter sends the message
  const query = typed.toLowerCase()
  const isStart = (p: string) => {
    const filePath = p.toLowerCase()
    return filePath.startsWith(query) || filePath.split("/").at(-1)!.startsWith(query)
  }
  const matches = paths.filter((p) => p.toLowerCase().includes(query))
  const sorted = [...matches.filter(isStart), ...matches.filter((p) => !isStart(p))]
  if (!sorted.length) return
  const sizes = new Map(getFileInfos().map((f) => [f.path, f.size])) // not of the local folder
  const options = sorted
    .slice(0, MAX_OPTIONS)
    .map((p) => ({ value: p, description: <Hint>{sizes.get(p)}</Hint> }))
  const hidden = sorted.length - options.length
  const footer = hidden > 0 ? `${hidden} more, type to filter` : undefined
  return { options, defaultIdx: 0, footer, range: { start, end } }
}
