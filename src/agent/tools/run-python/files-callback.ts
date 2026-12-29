import { MontyFileHandle, NOT_HANDLED, type OsCallback } from "@pydantic/monty/wasm"
import { createNotFoundError, type FileStore } from "@/agent/files"

// Answers the file access of Python code (open, pathlib, os) with the files of the store. Monty passes absolute and
// normalized paths. It reads local modules this way, too (import helper -> /helper.py)

/** Throws after an abort: the code continues until its time limit, but can't change files anymore. */
export function createFilesCallback(files: FileStore, signal?: AbortSignal): OsCallback {
  return (name, args) => {
    if (signal?.aborted) throw new Error("interrupted")
    const path = String(args[0])
    const text = String(args[1])
    switch (name) {
      case "open":
        return openFile(files, path, text, signal)
      case "Path.read_text":
        return files.read(path)
      case "Path.write_text":
        files.write(path, text)
        return countChars(text)
      case "Path.append_text": // each write to an open file
        return files.append(path, text, signal).then(() => countChars(text))
      case "Path.unlink":
        files.delete(path)
        return null
      case "Path.exists":
        return isDirectory(files, path) || files.has(path)
      case "Path.is_file":
        return path !== "/" && files.has(path)
      case "Path.is_dir":
        return isDirectory(files, path)
      case "Path.iterdir":
        if (!isDirectory(files, path)) throw createNotFoundError(path)
        return listNames(files, path)
      case "Path.mkdir": // directories are only prefixes of paths
        return null
      case "Path.scan": // not handled, it would look as if there were no files
        throw new Error("glob and walk are not supported, use os.listdir")
      default: // PermissionError, e.g. for bytes
        return NOT_HANDLED
    }
  }
}

// returns only a handle: reads and writes are separate calls. Monty rejects the modes x and + itself
async function openFile(files: FileStore, path: string, mode: string, signal?: AbortSignal) {
  if (mode.includes("b")) return NOT_HANDLED
  if (mode.startsWith("w")) files.write(path, "")
  else if (mode.startsWith("a")) await files.append(path, "", signal)
  else if (path === "/" || !files.has(path)) throw createNotFoundError(path)
  return new MontyFileHandle(path, mode)
}

const isDirectory = (files: FileStore, path: string) =>
  path === "/" || listNames(files, path).length > 0

function listNames(files: FileStore, directory: string) {
  const prefix = directory === "/" ? "" : `${directory.slice(1)}/`
  const paths = files.paths().filter((p) => p.startsWith(prefix))
  return [...new Set(paths.map((p) => p.slice(prefix.length).split("/")[0]))]
}

// as Python: an emoji is one character
const countChars = (text: string) => [...text].length
