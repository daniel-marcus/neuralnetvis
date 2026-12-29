import { askUser } from "./ask-user"
import { editFile, listFiles, readFile, writeFile } from "./files"
import { getCurrentTime } from "./get-current-time"
import { runBashTool } from "./run-bash"
import { runPythonTool } from "./run-python"
import { searchDocs } from "./search-docs"
import { searchFiles } from "./search-files"
import { searchWikipedia } from "./search-wikipedia"
import type { BuiltInTool } from "./types"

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
