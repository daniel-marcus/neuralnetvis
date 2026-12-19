import { calculate } from "./calculate"
import { getCurrentTime } from "./get-current-time"
import { getWeather } from "./get-weather"
import { runPythonTool } from "./run-python"
import type { BuiltInTool } from "./types"

export const builtInTools: BuiltInTool[] = [calculate, getCurrentTime, getWeather, runPythonTool]
