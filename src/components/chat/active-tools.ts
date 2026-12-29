import { builtInTools } from "@/agent/tools"
import { getBrowserModel, isCompletionModel } from "@/store/chat"
import type { BuiltInTool } from "@/agent/tools/types"

const LARGE_CONTEXT = 4096 // tokens

type ToolSwitches = Record<string, boolean>

// as switched by the user, otherwise the default for the model
export const isToolActive = (tool: BuiltInTool, modelName: string, switches: ToolSwitches) =>
  !isCompletionModel(modelName) &&
  (switches[tool.name] ??
    (!tool.isOptIn && (!tool.needsLargeContext || hasLargeContext(modelName))))

const hasLargeContext = (modelName: string) =>
  (getBrowserModel(modelName)?.contextLength ?? Infinity) >= LARGE_CONTEXT

export const getActiveTools = (modelName: string, switches: ToolSwitches) =>
  builtInTools.filter(
    (tool) => isToolActive(tool, modelName, switches) && (tool.isAvailable?.() ?? true),
  )
