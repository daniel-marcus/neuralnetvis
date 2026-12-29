import ignore from "ignore"
import { createDiff } from "../diff"
import { files, normalizePath } from "../files"
import { ToolOutput } from "../tool-output"
import type { BuiltInTool } from "./types"

// the context of the model is small
const MAX_CHARS = 2000 // per read
const MAX_ENTRIES = 60 // per list

const pathSchema = { type: "string", description: "e.g. notes.txt" }

export const listFiles: BuiltInTool = {
  name: "list_files",
  description: "List the available files, also those of the user (e.g. a code repository)",
  group: "files",
  needsLargeContext: true,
  parameters: {
    type: "object",
    properties: {
      path: { type: "string", description: "Only this directory, e.g. src (default: all)" },
      pattern: {
        type: "string",
        description: "Only matching files, also in subdirectories, e.g. *.test.ts (default: all)",
      },
    },
  },
  run: ({ path, pattern }) => {
    const prefix = getDirectoryPrefix(path)
    if (prefix && files.has(prefix)) throw new Error(`not a directory: ${path}, use read_file`)
    const paths = files.paths().filter((p) => p.startsWith(prefix))
    if (prefix && !paths.length) throw new Error(`no such directory: ${path}`)
    const patternText = String(pattern ?? "").trim()
    if (patternText) return listMatches(paths, prefix, patternText)
    if (paths.length <= MAX_ENTRIES) return { files: paths }
    // only one level, the model can go on with a directory
    const entries = groupByDirectory(paths, prefix)
    const note =
      entries.length > MAX_ENTRIES
        ? `only the first ${MAX_ENTRIES} of ${entries.length} entries, use a pattern to find others, e.g. *.ts`
        : "list a directory to see its files"
    return { files: entries.slice(0, MAX_ENTRIES), note }
  },
}

export const readFile: BuiltInTool = {
  name: "read_file",
  description: "Read a text file",
  group: "files",
  needsLargeContext: true,
  parameters: {
    type: "object",
    properties: {
      path: pathSchema,
      offset: {
        type: "integer",
        description: "Character to start from, to continue a truncated file (default: 0)",
      },
    },
    required: ["path"],
  },
  run: async ({ path, offset }) => {
    const content = await files.read(getPath(path))
    const start = Number(offset ?? 0) // some models pass numbers as strings
    if (!Number.isInteger(start) || start < 0) throw new Error(`invalid offset: ${offset}`)
    const total = `${content.length} characters in total`
    if (start > 0 && start >= content.length) throw new Error(`offset is after the end (${total})`)
    const end = start + MAX_CHARS
    if (content.length <= end) return content.slice(start)
    return `${content.slice(start, end)}... (truncated, ${total}, continue with offset ${end})`
  },
}

export const writeFile: BuiltInTool = {
  name: "write_file",
  // the chat shows links to files as downloads. Works better here than in the system prompt or the result
  description:
    "Write a text file, replaces an existing one. Link to it in your answer, e.g. [notes.txt](notes.txt)",
  group: "files",
  needsLargeContext: true,
  parameters: {
    type: "object",
    properties: {
      path: pathSchema,
      content: { type: "string" },
      append: { type: "boolean", description: "Add to the end instead (default: false)" },
    },
    required: ["path", "content"],
  },
  run: ({ path, content, append }, signal) => {
    const filePath = getPath(path)
    const text = getText(content, "content")
    return String(append) === "true"
      ? files.append(filePath, text, signal)
      : files.write(filePath, text)
  },
}

export const editFile: BuiltInTool = {
  name: "edit_file",
  description: "Replace a part of a text file, the rest stays as it is",
  group: "files",
  needsLargeContext: true,
  parameters: {
    type: "object",
    properties: {
      path: pathSchema,
      old_text: {
        type: "string",
        description: "Exact text to replace, long enough to occur only once in the file",
      },
      new_text: { type: "string", description: "Empty to delete the old text" },
    },
    required: ["path", "old_text", "new_text"],
  },
  run: async ({ path, old_text, new_text }, signal) => {
    const filePath = getPath(path)
    const oldText = getText(old_text, "old_text")
    const newText = getText(new_text, "new_text")
    if (!oldText) throw new Error("old_text is empty")
    if (oldText === newText) throw new Error("old_text and new_text are the same")
    const content = await files.read(filePath)
    signal?.throwIfAborted()
    const start = content.indexOf(oldText)
    if (start < 0) throw new Error("old_text not found, it has to match the file exactly")
    if (content.includes(oldText, start + 1)) {
      throw new Error("old_text occurs more than once, add more of the text around it")
    }
    const end = start + oldText.length
    const newContent = content.slice(0, start) + newText + content.slice(end)
    const info = files.write(filePath, newContent)
    return new ToolOutput(info, createDiff(content, newContent))
  },
}

/** With a slash at the end, empty for the root */
export function getDirectoryPrefix(path: unknown) {
  const text = String(path ?? "").trim()
  return /^[./]*$/.test(text) ? "" : `${normalizePath(text)}/`
}

// not grouped by directory, that would hide the matches
function listMatches(paths: string[], prefix: string, pattern: string) {
  // the syntax of .gitignore: without a slash, it matches at any depth
  if (/[{}]|^!/.test(pattern)) {
    throw new Error(`invalid pattern: ${pattern}, {a,b} and ! are not supported, use one per call`)
  }
  const matcher = ignore().add(pattern.replace(/^\.\//, "/"))
  const matches = paths.filter((path) => matcher.ignores(path.slice(prefix.length)))
  if (!matches.length) return { files: [], note: "no matching files" }
  if (matches.length <= MAX_ENTRIES) return { files: matches }
  const note = `only the first ${MAX_ENTRIES} of ${matches.length} files, use a path or a longer pattern`
  return { files: matches.slice(0, MAX_ENTRIES), note }
}

// directories first, with their number of files: src/ (12 files)
function groupByDirectory(paths: string[], prefix: string) {
  const directories = new Map<string, number>()
  const names: string[] = []
  for (const path of paths) {
    const slashIdx = path.indexOf("/", prefix.length)
    if (slashIdx < 0) names.push(path)
    else {
      const directory = path.slice(0, slashIdx + 1)
      directories.set(directory, (directories.get(directory) ?? 0) + 1)
    }
  }
  return [...[...directories].map(([path, count]) => `${path} (${count} files)`), ...names]
}

function getPath(path: unknown) {
  if (!path) throw new Error("path is missing")
  return String(path)
}

// may be empty
function getText(value: unknown, name: string) {
  if (value === undefined || value === null) throw new Error(`${name} is missing`)
  // some models pass the content of JSON files as an object
  return typeof value === "object" ? JSON.stringify(value, null, 2) : String(value)
}
