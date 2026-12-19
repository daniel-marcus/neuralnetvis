import { createDiff } from "../diff"
import { files } from "../files"
import { ToolOutput } from "../tool-output"
import type { BuiltInTool } from "./types"

const MAX_CHARS = 2000 // per read: the context of the model is small

const pathSchema = { type: "string", description: "e.g. notes.txt" }

export const listFiles: BuiltInTool = {
  name: "list_files",
  description: "List the files in your scratchpad",
  needsLargeContext: true,
  parameters: { type: "object", properties: {} },
  run: () => ({ files: files.list() }),
}

export const readFile: BuiltInTool = {
  name: "read_file",
  description: "Read a text file",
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
  run: ({ path, offset }) => {
    const content = files.read(getPath(path))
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
  run: ({ path, content, append }) => {
    const filePath = getPath(path)
    const text = getText(content, "content")
    return String(append) === "true" ? files.append(filePath, text) : files.write(filePath, text)
  },
}

export const editFile: BuiltInTool = {
  name: "edit_file",
  description: "Replace a part of a text file, the rest stays as it is",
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
  run: ({ path, old_text, new_text }) => {
    const filePath = getPath(path)
    const oldText = getText(old_text, "old_text")
    const newText = getText(new_text, "new_text")
    if (!oldText) throw new Error("old_text is empty")
    if (oldText === newText) throw new Error("old_text and new_text are the same")
    const content = files.read(filePath)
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
