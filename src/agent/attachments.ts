import { checkFileSize, type FileInfo, type FileStore } from "./files"
import { decodeText } from "./text"
import { getErrorMessage } from "@/utils/error"

// Files of the user: added to the virtual file system and mentioned in a message as @data.csv

const MAX_COMPLETE_CHARS = 1000 // smaller files are part of the message
const MAX_PREVIEW_CHARS = 300
const MAX_PREVIEW_LINES = 5
const MAX_CHARS_WITHOUT_TOOLS = 2000 // the model can't read the rest
const MAX_TOTAL_CHARS = 3000 // of all files in a message: the context of the model is small

const MENTION = /(?<![\p{L}\p{N}_])@([\p{L}\p{N}._/-]+)/gu // not in mail addresses
const MENTION_BEFORE_CARET = /(?<![\p{L}\p{N}_])@([\p{L}\p{N}._/-]*)$/u
const PATH_START = /^[\p{L}\p{N}._/-]*/u

export interface Mention {
  path: string
  start: number // of the @
  end: number // exclusive
}

/** Never replaces another file: a second data.csv gets data-2.csv. Throws if it isn't a text file. */
export async function addUserFile(files: FileStore, file: File): Promise<FileInfo> {
  checkFileSize(file.name, file.size / 3) // before reading it: UTF-8 has up to 3 bytes per UTF-16 unit
  const content = decodeText(await file.arrayBuffer())
  if (content === undefined) throw new Error(`not a text file (UTF-8): ${file.name}`)
  const info = files.write(await getFreePath(files, toMentionable(file.name), content), content)
  files.hasUserFiles = true
  return info
}

// macOS has decomposed umlauts in file names, typed ones are composed
const toMentionable = (name: string) =>
  name
    .normalize("NFC")
    .replace(/[^\p{L}\p{N}._-]+/gu, "-")
    .replace(/\.+$/, "") || "file"

async function getFreePath(files: FileStore, name: string, content: string) {
  const dotIdx = name.lastIndexOf(".")
  const stemEnd = dotIdx > 0 ? dotIdx : name.length
  let path = name
  const isTaken = async () =>
    // the same file again is no new one. Unreadable ones are different
    files.has(path) && (await files.read(path).catch(() => undefined)) !== content
  for (let i = 2; await isTaken(); i++) {
    path = `${name.slice(0, stemEnd)}-${i}${name.slice(stemEnd)}`
  }
  return path
}

/**
 * The message for the model: the text with a note for each mentioned file. The note has the whole file if it is small,
 * otherwise its first lines and the tools to read it. Unknown files stay plain text.
 */
export async function attachFiles(text: string, files: FileStore, toolNames: string[]) {
  const mentioned = getMentionedFiles(text, files)
  const maxChars = Math.floor(MAX_TOTAL_CHARS / mentioned.length)
  const notes = await Promise.all(
    mentioned.map(async (path) => {
      try {
        return createNote(path, await files.read(path), toolNames, maxChars)
      } catch (e) {
        // of a local folder: binary, too large or deleted since
        return `[Attached file: ${path}, can't be read: ${getErrorMessage(e)}]`
      }
    }),
  )
  return [text, ...notes].join("\n\n")
}

function getMentionedFiles(text: string, files: FileStore) {
  return [...new Set(findMentions(text, files).map((m) => m.path))].toSorted()
}

/** All mentions of existing files */
export function findMentions(text: string, files: FileStore): Mention[] {
  const paths = new Set(files.paths())
  return [...text.matchAll(MENTION)].flatMap(({ 1: word, index: start }) => {
    // the dot may be the end of the sentence
    const path = [word, word.replace(/\.+$/, "")].find((p) => paths.has(p))
    return path ? { path, start, end: start + 1 + path.length } : []
  })
}

/** The mention that is being typed, the file may not exist. typed: the part of the path before the caret */
export function findMentionAt(text: string, caret: number): (Mention & { typed: string }) | null {
  const match = text.slice(0, caret).match(MENTION_BEFORE_CARET)
  if (!match) return null
  const [, typed] = match
  const [rest] = text.slice(caret).match(PATH_START)!
  return { path: typed + rest, typed, start: match.index!, end: caret + rest.length }
}

// not e.g. with spaces, as the model may name them
export const isMentionable = (path: string) => path.match(PATH_START)?.[0] === path

function createNote(path: string, content: string, toolNames: string[], maxChars: number) {
  const chars = content.length
  const title = `Attached file: ${path}, ${chars} characters`
  if (chars <= Math.min(MAX_COMPLETE_CHARS, maxChars)) return `[${title}]\n${content}`
  const readers = ["read_file", "run_python"].filter((name) => toolNames.includes(name))
  if (!readers.length) {
    const limit = Math.min(MAX_CHARS_WITHOUT_TOOLS, maxChars)
    if (chars <= limit) return `[${title}]\n${content}`
    return `[${title}. Only the first ${limit} are shown, you can't read the rest]\n${content.slice(0, limit)}`
  }
  const preview = content
    .split("\n", MAX_PREVIEW_LINES)
    .join("\n")
    .slice(0, Math.min(MAX_PREVIEW_CHARS, maxChars))
  return `[${title}. Use ${readers.join(" or ")} to read it, it starts with:]\n${preview}...`
}
