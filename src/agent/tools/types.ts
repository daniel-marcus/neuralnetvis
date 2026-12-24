import type { Tool } from "../types"

export interface BuiltInTool extends Tool {
  note?: string // for the user, not for the model
  needsLargeContext?: boolean // off by default for models with a small context
  isOptIn?: boolean // off by default for all models
}
