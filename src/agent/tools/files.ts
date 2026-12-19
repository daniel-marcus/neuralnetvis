import { files } from "../files"
import type { BuiltInTool } from "./types"

const MAX_CHARS = 2000 // of a file: the context of the model is small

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
    properties: { path: pathSchema },
    required: ["path"],
  },
  run: ({ path }) => {
    const content = files.read(getPath(path))
    if (content.length <= MAX_CHARS) return content
    return `${content.slice(0, MAX_CHARS)}... (truncated, ${content.length} characters in total)`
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
    if (content === undefined || content === null) throw new Error("content is missing") // may be ""
    // some models pass the content of JSON files as an object
    const text = typeof content === "object" ? JSON.stringify(content, null, 2) : String(content)
    return String(append) === "true" ? files.append(filePath, text) : files.write(filePath, text)
  },
}

function getPath(path: unknown) {
  if (!path) throw new Error("path is missing")
  return String(path)
}
