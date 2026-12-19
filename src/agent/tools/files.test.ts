import { beforeEach, describe, expect, it } from "vitest"
import { files } from "../files"
import { ToolOutput } from "../tool-output"
import { editFile, listFiles, readFile, writeFile } from "./files"

beforeEach(() => files.clear()) // shared by all test files

describe("file tools", () => {
  it("write, append, read and list", () => {
    expect(writeFile.run({ path: "/a.txt", content: "a" })).toEqual({ path: "a.txt", chars: 1 })
    writeFile.run({ path: "a.txt", content: "b" })
    writeFile.run({ path: "a.txt", content: "c", append: true })
    expect(readFile.run({ path: "a.txt" })).toBe("bc")
    expect(listFiles.run({})).toEqual({ files: [{ path: "a.txt", chars: 2 }] })
  })

  it("cut long files, the rest can be read with an offset", () => {
    files.write("a.txt", "x".repeat(2000))
    expect(readFile.run({ path: "a.txt" })).toHaveLength(2000)
    files.append("a.txt", "yy")
    const cut = `${"x".repeat(2000)}... (truncated, 2002 characters in total, continue with offset 2000)`
    expect(readFile.run({ path: "a.txt" })).toBe(cut)
    expect(readFile.run({ path: "a.txt", offset: 2000 })).toBe("yy")
    expect(readFile.run({ path: "a.txt", offset: "2001" })).toBe("y")
  })

  it("throw for invalid offsets", () => {
    files.write("a.txt", "abc")
    for (const offset of [-1, 1.5, "x"]) {
      expect(() => readFile.run({ path: "a.txt", offset })).toThrow(`invalid offset: ${offset}`)
    }
    const error = "offset is after the end (3 characters in total)"
    expect(() => readFile.run({ path: "a.txt", offset: 3 })).toThrow(error)
    files.write("empty.txt", "")
    expect(readFile.run({ path: "empty.txt", offset: 0 })).toBe("")
  })

  it("edit a part of a file", () => {
    files.write("a.txt", "one two three")
    const edit = (old_text: unknown, new_text: unknown) =>
      editFile.run({ path: "/a.txt", old_text, new_text })
    const output = edit("two", "$& 2") as ToolOutput // no replacement patterns
    expect(output).toBeInstanceOf(ToolOutput)
    expect(output.result).toEqual({ path: "a.txt", chars: 14 })
    expect(output.diff).toEqual([
      [
        { type: "remove", number: 1, text: "one two three" },
        { type: "add", number: 1, text: "one $& 2 three" },
      ],
    ])
    expect(files.read("a.txt")).toBe("one $& 2 three")
    edit(" $& 2", "")
    expect(files.read("a.txt")).toBe("one three")
  })

  it("don't edit without a single match", () => {
    files.write("a.txt", "aaa b")
    const edit = (args: object) => () => editFile.run({ path: "a.txt", new_text: "x", ...args })
    expect(edit({ old_text: "c" })).toThrow("old_text not found")
    expect(edit({ old_text: "aa" })).toThrow("old_text occurs more than once") // overlapping
    expect(edit({ old_text: "" })).toThrow("old_text is empty")
    expect(edit({ old_text: "b", new_text: "b" })).toThrow("old_text and new_text are the same")
    expect(edit({})).toThrow("old_text is missing")
    expect(edit({ old_text: "b", new_text: undefined })).toThrow("new_text is missing")
    expect(edit({ path: "b.txt", old_text: "b" })).toThrow("no such file: b.txt")
    expect(files.read("a.txt")).toBe("aaa b")
  })

  it("accept empty content and objects", () => {
    expect(writeFile.run({ path: "a.txt", content: "" })).toEqual({ path: "a.txt", chars: 0 })
    writeFile.run({ path: "a.json", content: { a: 1 } })
    expect(files.read("a.json")).toBe('{\n  "a": 1\n}')
  })

  it("throw for missing arguments and files", () => {
    expect(() => writeFile.run({ content: "a" })).toThrow("path is missing")
    expect(() => writeFile.run({ path: "a.txt" })).toThrow("content is missing")
    expect(() => readFile.run({})).toThrow("path is missing")
    expect(() => readFile.run({ path: "a.txt" })).toThrow("no such file: a.txt")
  })
})
