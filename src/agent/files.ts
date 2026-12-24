// A small virtual file system for text files, the scratchpad of the model, also for files of the
// user (see attachments.ts). Only in memory

const MAX_FILE_CHARS = 1_000_000
const MAX_TOTAL_CHARS = 5_000_000

export interface FileInfo {
  path: string
  chars: number
}

// Paths are relative to the root, directories are only prefixes of them (data/a.csv)
export class FileStore {
  private contents = new Map<string, string>()

  read(path: string) {
    const content = this.contents.get(normalizePath(path))
    if (content === undefined) throw createNotFoundError(path)
    return content
  }

  write(path: string, content: string): FileInfo {
    const key = normalizePath(path)
    this.checkSize(key, content.length)
    const otherChars = this.list().reduce((sum, f) => (f.path === key ? sum : sum + f.chars), 0)
    if (otherChars + content.length > MAX_TOTAL_CHARS) {
      throw new Error(`no space left (max. ${MAX_TOTAL_CHARS} characters in all files)`)
    }
    this.contents.set(key, content)
    return { path: key, chars: content.length }
  }

  checkSize(path: string, chars: number) {
    if (chars <= MAX_FILE_CHARS) return
    throw new Error(`file too large: ${path} (max. ${MAX_FILE_CHARS} characters)`)
  }

  // creates the file, if necessary
  append(path: string, content: string) {
    return this.write(path, (this.contents.get(normalizePath(path)) ?? "") + content)
  }

  delete(path: string) {
    if (!this.contents.delete(normalizePath(path))) throw createNotFoundError(path)
  }

  has(path: string) {
    return this.contents.has(normalizePath(path))
  }

  list(): FileInfo[] {
    const paths = [...this.contents.keys()].toSorted()
    return paths.map((path) => ({ path, chars: this.contents.get(path)!.length }))
  }

  clear() {
    this.contents.clear()
  }
}

// shared by the tools and the chat
export const files = new FileStore()

// /notes.txt, ./notes.txt and notes.txt are the same file. ".." can't leave the root
function normalizePath(path: string) {
  const parts: string[] = []
  for (const part of path.trim().split("/")) {
    if (part === "..") parts.pop()
    else if (part && part !== ".") parts.push(part)
  }
  if (!parts.length) throw new Error("path is empty")
  return parts.join("/")
}

export function createNotFoundError(path: string) {
  const error = new Error(`no such file: ${path.replace(/^\/+/, "") || "/"}`)
  error.name = "FileNotFoundError" // gets the Python exception, see run-python/files-callback.ts
  return error
}
