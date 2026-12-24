import { calculate } from "./calculate"
import { editFile, listFiles, readFile, writeFile } from "./files"
import { getCurrentTime } from "./get-current-time"
import { getWeather } from "./get-weather"
import { runPythonTool } from "./run-python"
import { searchFiles } from "./search-files"
import { searchWikipedia } from "./search-wikipedia"
import type { BuiltInTool } from "./types"

export const builtInTools: BuiltInTool[] = [
  calculate,
  getCurrentTime,
  getWeather,
  searchWikipedia,
  runPythonTool,
  listFiles,
  searchFiles,
  readFile,
  writeFile,
  editFile,
]
