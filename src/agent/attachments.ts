import type { FileInfo, FileStore } from "./files"

// Files of the user: added to the virtual file system and mentioned in a message as @data.csv

const MAX_COMPLETE_CHARS = 1000 // smaller files are part of the message
const MAX_PREVIEW_CHARS = 300
const MAX_PREVIEW_LINES = 5
const MAX_CHARS_WITHOUT_TOOLS = 2000 // the model can't read the rest
const MAX_TOTAL_CHARS = 3000 // of all files in a message: the context of the model is small

const MENTION = /(?<![\p{L}\p{N}_])@([\p{L}\p{N}._/-]+)/gu // not in mail addresses

/** Never replaces another file: a second data.csv gets data-2.csv. Throws if it isn't a text file. */
export async function addUserFile(files: FileStore, file: File): Promise<FileInfo> {
  files.checkSize(file.name, file.size / 3) // before reading it: UTF-8 has up to 3 bytes per UTF-16 unit
  const content = decodeText(await file.arrayBuffer())
  if (content === undefined) throw new Error(`not a text file (UTF-8): ${file.name}`)
  return files.write(getFreePath(files, toMentionable(file.name), content), content)
}

function decodeText(buffer: ArrayBuffer) {
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(buffer)
    // only \n, as the model writes it: edit_file needs exact matches
    return text.includes("\0") ? undefined : text.replace(/\r\n?/g, "\n")
  } catch {
    return undefined
  }
}

// macOS has decomposed umlauts in file names, typed ones are composed
const toMentionable = (name: string) =>
  name
    .normalize("NFC")
    .replace(/[^\p{L}\p{N}._-]+/gu, "-")
    .replace(/\.+$/, "") || "file"

function getFreePath(files: FileStore, name: string, content: string) {
  const dotIdx = name.lastIndexOf(".")
  const stemEnd = dotIdx > 0 ? dotIdx : name.length
  let path = name
  // the same file again is no new one
  for (let i = 2; files.has(path) && files.read(path) !== content; i++) {
    path = `${name.slice(0, stemEnd)}-${i}${name.slice(stemEnd)}`
  }
  return path
}

/**
 * The message for the model: the text with a note for each mentioned file. The note has the whole file if it is small,
 * otherwise its first lines and the tools to read it. Unknown files stay plain text.
 */
export function attachFiles(text: string, files: FileStore, toolNames: string[]) {
  const mentioned = getMentionedFiles(text, files)
  const maxChars = Math.floor(MAX_TOTAL_CHARS / mentioned.length)
  const notes = mentioned.map((info) =>
    createNote(info, files.read(info.path), toolNames, maxChars),
  )
  return [text, ...notes].join("\n\n")
}

function getMentionedFiles(text: string, files: FileStore) {
  const infos = new Map(files.list().map((f) => [f.path, f]))
  const mentioned = [...text.matchAll(MENTION)].flatMap(
    // the dot may be the end of the sentence
    ([, path]) => infos.get(path) ?? infos.get(path.replace(/\.+$/, "")) ?? [],
  )
  return [...new Set(mentioned)]
}

function createNote(
  { path, chars }: FileInfo,
  content: string,
  toolNames: string[],
  maxChars: number,
) {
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
