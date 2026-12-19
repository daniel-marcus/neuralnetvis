import { builtInTools } from "@/agent/tools"
import { BROWSER_MODEL } from "@/store/chat"
import type { BuiltInTool } from "@/agent/tools/types"

type ToolSwitches = Record<string, boolean>

// as switched by the user, otherwise the default for the model
export const isToolActive = (tool: BuiltInTool, modelName: string, switches: ToolSwitches) =>
  switches[tool.name] ?? !(tool.needsLargeContext && modelName === BROWSER_MODEL.name)

export const getActiveTools = (modelName: string, switches: ToolSwitches) =>
  builtInTools.filter((tool) => isToolActive(tool, modelName, switches))
