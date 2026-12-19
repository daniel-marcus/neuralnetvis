import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, test } from "vitest"
import { createDiff } from "@/agent/diff"
import { createTurn, type ToolRun } from "@/agent/turn"
import { TurnView } from "./turn-view"

function getText(run: ToolRun) {
  const turn = { ...createTurn("Hi"), steps: [{ text: "", toolRuns: [run] }], isRunning: false }
  const html = renderToStaticMarkup(<TurnView turn={turn} showTrace={false} />)
  return html.replace(/<[^>]+>/g, "").replaceAll("&quot;", '"')
}

const args = { path: "a.txt", old_text: "b", new_text: "x" }
const call = { name: "edit_file", args }

describe("TurnView", () => {
  test("shows a diff instead of the texts of an edit", () => {
    const text = getText({ call, result: "ok", diff: createDiff("a\nb", "a\nx") })
    expect(text).toContain('edit_file(path="a.txt") → ok1 a2-b2+x')
    expect(text).not.toContain("old_text")
  })

  test("shows all arguments of a failed edit", () => {
    const text = getText({ call, result: "not found", isError: true })
    expect(text).toContain('edit_file(path="a.txt", old_text="b", new_text="x") → not found')
  })
})
