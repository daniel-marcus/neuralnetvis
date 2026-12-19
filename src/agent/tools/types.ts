import type { Tool } from "../types"

export interface BuiltInTool extends Tool {
  note?: string // for the user, not for the model
}
