import { files } from "@/agent/files"
import { runBash } from "./bash"
import type { BuiltInTool } from "../types"

export const runBashTool: BuiltInTool = {
  name: "bash",
  description:
    "Run a bash command on the available files, e.g. rg, find, sed, awk, jq, sort and pipes. No git, network or other programs. Each call starts in the directory of the files",
  note: "experimental, simulated",
  isOptIn: true,
  parameters: {
    type: "object",
    properties: {
      command: { type: "string", description: "e.g. rg -n 'foo|bar' src | head -20" },
    },
    required: ["command"],
  },
  run: ({ command }, signal) => {
    const text = String(command ?? "")
    if (!text.trim()) throw new Error("command is missing")
    return runBash(text, files, signal)
  },
}
