import { askUser } from "./ask-user"
import { editFile, listFiles, readFile, writeFile } from "./files"
import { getCurrentTime } from "./get-current-time"
import { runBashTool } from "./run-bash"
import { runPythonTool } from "./run-python"
import { searchDocs } from "./search-docs"
import { searchFiles } from "./search-files"
import { searchWikipedia } from "./search-wikipedia"
import type { BuiltInTool, ToolGroup } from "./types"

// for the user, not for the model
export const toolGroups: Record<ToolGroup, string> = {
  files: "all file tools",
}

// the tools of a group have to be next to each other, see /tools
export const builtInTools: BuiltInTool[] = [
  getCurrentTime,
  searchWikipedia,
  runPythonTool,
  runBashTool,
  listFiles,
  searchFiles,
  searchDocs,
  readFile,
  writeFile,
  editFile,
  askUser,
]
