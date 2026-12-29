import type { Tool } from "../types"

export type ToolGroup = "files"

export interface BuiltInTool extends Tool {
  group?: ToolGroup // to switch several tools at once
  note?: string // for the user, not for the model
  needsLargeContext?: boolean // off by default for models with a small context
  isOptIn?: boolean // off by default for all models
  isAvailable?: () => boolean // false: the model doesn't get it, even if it is on (default: true)
  unavailableNote?: string // for the user: what is missing then
}
