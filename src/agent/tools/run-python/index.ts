import { files } from "../../files"
import { runPython } from "./python"
import type { BuiltInTool } from "../types"

export const runPythonTool: BuiltInTool = {
  name: "run_python",
  description:
    "Run Python code and get its output. Only the standard library, no network. Can open the files of your scratchpad",
  note: "sandboxed, 9 MB download",
  parameters: {
    type: "object",
    properties: {
      code: { type: "string", description: "Python code that prints the result" },
    },
    required: ["code"],
  },
  run: ({ code }, signal) => {
    if (!code) throw new Error("code is missing")
    return runPython(String(code), { signal, files })
  },
}
