import { findMentionAt, isMentionable } from "@/agent/attachments"
import { getFileInfos, Hint, type Menu } from "./commands"
import type { TextRange } from "../tui"

export interface MentionMenu extends Menu {
  range: TextRange // of the input, replaced by the picked option
}

// The files for the @word at the caret, if there is something to complete
export function getMentionMenu(input: string, caret: number): MentionMenu | undefined {
  if (input.startsWith("/")) return // a command
  const mention = findMentionAt(input, caret)
  if (!mention) return
  const { start, end, path, typed } = mention
  const infos = getFileInfos().filter((f) => isMentionable(f.path))
  if (infos.some((f) => f.path === path)) return // complete: Enter sends the message
  const query = typed.toLowerCase()
  const isStart = (f: { path: string }) => {
    const filePath = f.path.toLowerCase()
    return filePath.startsWith(query) || filePath.split("/").at(-1)!.startsWith(query)
  }
  const matches = infos.filter((f) => f.path.toLowerCase().includes(query))
  const sorted = [...matches.filter(isStart), ...matches.filter((f) => !isStart(f))]
  if (!sorted.length) return
  const options = sorted.map((f) => ({ value: f.path, description: <Hint>{f.size}</Hint> }))
  return { options, defaultIdx: 0, range: { start, end } }
}
