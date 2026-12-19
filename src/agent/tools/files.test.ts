import { beforeEach, describe, expect, it } from "vitest"
import { files } from "../files"
import { listFiles, readFile, writeFile } from "./files"

beforeEach(() => files.clear()) // shared by all test files

describe("file tools", () => {
  it("write, append, read and list", () => {
    expect(writeFile.run({ path: "/a.txt", content: "a" })).toEqual({ path: "a.txt", chars: 1 })
    writeFile.run({ path: "a.txt", content: "b" })
    writeFile.run({ path: "a.txt", content: "c", append: true })
    expect(readFile.run({ path: "a.txt" })).toBe("bc")
    expect(listFiles.run({})).toEqual({ files: [{ path: "a.txt", chars: 2 }] })
  })

  it("cut long files", () => {
    files.write("a.txt", "x".repeat(2000))
    expect(readFile.run({ path: "a.txt" })).toHaveLength(2000)
    files.append("a.txt", "yy")
    const cut = `${"x".repeat(2000)}... (truncated, 2002 characters in total)`
    expect(readFile.run({ path: "a.txt" })).toBe(cut)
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
