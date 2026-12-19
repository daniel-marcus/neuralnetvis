import { renderToStaticMarkup } from "react-dom/server"
import { beforeEach, describe, expect, test } from "vitest"
import { files } from "@/agent/files"
import { useGlobalStore } from "@/store"
import { runCommand } from "./commands"

// the printed lines as text
function run(input: string) {
  useGlobalStore.getState().chat.update({ items: [] })
  runCommand(input, () => {})
  return useGlobalStore
    .getState()
    .chat.items.map((item) =>
      item.type === "output"
        ? renderToStaticMarkup(<>{item.content}</>).replace(/<[^>]+>/g, "")
        : undefined,
    )
}

describe("/files", () => {
  beforeEach(() => files.clear()) // shared by all test files

  test("lists the files with their sizes and the total", () => {
    files.write("a.txt", "ä") // 2 bytes
    files.write("data/b.csv", "x".repeat(1234))
    expect(run("/files").slice(-4)).toEqual([
      "   2 B  a.txt",
      "1.2 KB  data/b.csv",
      "",
      "1.2 KB  2 files · download all",
    ])
  })

  test("has no summary for a single file", () => {
    files.write("a.txt", "")
    expect(run("/files").at(-1)).toBe("0 B  a.txt")
  })
})
