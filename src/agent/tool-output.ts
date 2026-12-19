import type { DiffHunk } from "./diff"

// Returned by tools that have more to show to the user than the model has to know
export class ToolOutput {
  constructor(
    readonly result: unknown, // for the model, as if it was returned directly
    readonly diff?: DiffHunk[], // only for the user: the model knows its own changes
  ) {}
}
