// A small virtual file system for text files, the scratchpad of the model, also for files of the
// user (see attachments.ts). Only in memory, optionally on top of a local folder (see folder.ts): its files can be
// read, but changes stay in memory and hide the original

const MAX_FILE_CHARS = 1_000_000
const MAX_TOTAL_CHARS = 5_000_000 // in memory

export interface FileInfo {
  path: string
  chars: number
}

export interface MountedFolder {
  name: string
  files: Map<string, () => Promise<string>> // by normalized path
  isIncomplete?: boolean // too many files
}

// Paths are relative to the root, directories are only prefixes of them (data/a.csv)
export class FileStore {
  /** Whether there have been files of the user since the last clear(): the model may still know them, see permissions.ts */
  hasUserFiles = false
  private contents = new Map<string, string>()
  private folder?: MountedFolder
  private sortedPaths?: string[] // cached: a folder can have thousands

  /** Replaces the previous folder, without one it is only removed. Files in memory are kept. */
  mount(folder?: MountedFolder) {
    this.folder = folder
    if (folder) this.hasUserFiles = true
    this.sortedPaths = undefined
  }

  async read(path: string) {
    const key = normalizePath(path)
    const content = this.contents.get(key) ?? (await this.folder?.files.get(key)?.())
    if (content === undefined) throw createNotFoundError(path)
    return content
  }

  write(path: string, content: string): FileInfo {
    const key = normalizePath(path)
    checkFileSize(key, content.length)
    const otherChars = this.list().reduce((sum, f) => (f.path === key ? sum : sum + f.chars), 0)
    if (otherChars + content.length > MAX_TOTAL_CHARS) {
      throw new Error(`no space left (max. ${MAX_TOTAL_CHARS} characters in all files)`)
    }
    if (!this.contents.has(key)) this.sortedPaths = undefined
    this.contents.set(key, content)
    return { path: key, chars: content.length }
  }

  /** Creates the file, if necessary. The signal prevents the change, if it is aborted while reading. */
  async append(path: string, content: string, signal?: AbortSignal) {
    const previous = this.has(path) ? await this.read(path) : ""
    signal?.throwIfAborted()
    return this.write(path, previous + content)
  }

  delete(path: string) {
    const key = normalizePath(path)
    if (this.folder?.files.has(key)) {
      const error = new Error(`can't delete files of the user's folder: ${key}`)
      error.name = "PermissionError" // see createNotFoundError
      throw error
    }
    if (!this.contents.delete(key)) throw createNotFoundError(path)
    this.sortedPaths = undefined
  }

  has(path: string) {
    const key = normalizePath(path)
    return this.contents.has(key) || !!this.folder?.files.has(key)
  }

  /** All files, incl. those of the folder */
  paths(): readonly string[] {
    this.sortedPaths ??= [
      ...new Set([...this.contents.keys(), ...(this.folder?.files.keys() ?? [])]),
    ].toSorted()
    return this.sortedPaths
  }

  /** Only the files in memory */
  list(): FileInfo[] {
    return this.entries().map(([path, content]) => ({ path, chars: content.length }))
  }

  /** Only the files in memory, with their content */
  entries() {
    return [...this.contents].toSorted(([a], [b]) => (a < b ? -1 : 1))
  }

  /** Also removes the folder, but never changes it. */
  clear() {
    this.contents.clear()
    this.mount(undefined)
    this.hasUserFiles = false
  }
}

// shared by the tools and the chat
export const files = new FileStore()

export function checkFileSize(path: string, chars: number) {
  if (chars <= MAX_FILE_CHARS) return
  throw new Error(`file too large: ${path} (max. ${MAX_FILE_CHARS} characters)`)
}

// /notes.txt, ./notes.txt and notes.txt are the same file. ".." can't leave the root
export function normalizePath(path: string) {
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
