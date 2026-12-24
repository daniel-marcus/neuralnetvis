import { askUser } from "./ask-user"
import { editFile, listFiles, readFile, writeFile } from "./files"
import { getCurrentTime } from "./get-current-time"
import { runPythonTool } from "./run-python"
import { searchFiles } from "./search-files"
import { searchWikipedia } from "./search-wikipedia"
import type { BuiltInTool } from "./types"

export const builtInTools: BuiltInTool[] = [
  getCurrentTime,
  searchWikipedia,
  runPythonTool,
  listFiles,
  searchFiles,
  readFile,
  writeFile,
  editFile,
  askUser,
]
