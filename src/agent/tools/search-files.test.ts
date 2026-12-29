import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { files } from "../files"
import { readFile } from "./files"
import { searchFiles } from "./search-files"

beforeEach(() => files.clear()) // shared by all test files
afterEach(() => files.clear()) // a mounted folder would make tools of other test files ask for network access

const search = async (query: unknown, path?: string) =>
  String(await searchFiles.run({ query, path })).split("\n")

describe("search_files", () => {
  it("finds lines and paths, ignores case", async () => {
    files.write("src/a.ts", "const x = 1\n  foo(X + 1)\n")
    files.write("foo.txt", "")
    expect(await search("FOO(x")).toEqual(["src/a.ts:2 (offset 12): foo(X + 1)"])
    expect(await search("foo")).toEqual(["foo.txt", "src/a.ts:2 (offset 12): foo(X + 1)"])
    expect(await search("nope")).toEqual(["(no matches)"])
    expect(await search(".*")).toEqual(["(no matches)"])
  })

  it("has offsets for read_file, also in long lines", async () => {
    files.write("a.txt", `first\n${"x".repeat(5000)}needle${"y".repeat(5000)}`)
    const [line] = await search("needle")
    expect(line.length).toBeLessThan(200)
    const offset = line.match(/offset (\d+)/)![1]
    expect(await readFile.run({ path: "a.txt", offset })).toContain("needle")
  })

  it("falls back to the files with the most of the words", async () => {
    files.write("src/get-weather.ts", "a\nexport const getWeather: Tool = {}")
    files.write("src/tools.ts", "type Tool = {}\ninterface Tool {}\nTool")
    files.write("weather.png.txt", "")
    files.write("b.txt", "where is the")
    files.write("words.json", `weather tool ${"x".repeat(1000)}`)
    expect(await search("where is the weather tool")).toEqual([
      "(no exact matches, these files have the most of the words, best first:)",
      "src/get-weather.ts:2 (offset 2): export const getWeather: Tool = {}",
      "src/tools.ts:1 (offset 0): type Tool = {}",
      "src/tools.ts:2 (offset 15): interface Tool {}",
      "weather.png.txt",
    ])
  })

  it("only searches the given directory or file", async () => {
    for (const path of ["src/a.ts", "src2/a.ts", "b.ts"]) files.write(path, "foo")
    expect(await search("foo", "src")).toEqual(["src/a.ts:1 (offset 0): foo"])
    expect(await search("foo", "/b.ts")).toEqual(["b.ts:1 (offset 0): foo"])
    expect(await search("foo", ".")).toHaveLength(3)
    await expect(search("foo", "nope")).rejects.toThrow("no such file or directory: nope")
    await expect(search(" ")).rejects.toThrow("query is missing")
  })

  it("limits the lines per file", async () => {
    files.write("0.txt", "foo\n".repeat(8))
    const lines = await search("foo")
    expect(lines).toHaveLength(6)
    expect(lines.at(-1)).toBe("0.txt: 3 more lines")
  })

  it("tells about files that can't be read", async () => {
    const read = () => Promise.reject(new Error("not a text file"))
    files.mount({ name: "repo", files: new Map([["a.dat", read]]) })
    const [first, second] = await search("foo")
    expect(first).toBe("(no matches)")
    expect(second).toContain("1 files could not be searched")
  })

  it("lists the files instead if the lines don't fit", async () => {
    files.write("foo.ts", "foo")
    files.write("src/a.ts", "foo\nfoo\n")
    files.write("bar.ts", "bar")
    for (let i = 0; i < 40; i++) files.write(`${i}.txt`, "foo")
    const lines = await search("foo")
    expect(lines).toHaveLength(43)
    expect(lines.slice(0, 3)).toEqual([
      "(too many matching lines, these are the files, use a path to see their lines:)",
      "foo.ts (path, 1 line)", // paths first
      "0.txt (1 line)",
    ])
    expect(lines.at(-1)).toBe("src/a.ts (2 lines)")
    for (let i = 40; i < 110; i++) files.write(`${i}.txt`, "foo")
    const moreLines = await search("foo")
    expect(moreLines).toHaveLength(102)
    expect(moreLines.at(-1)).toBe("(12 more files, use a path or a longer query)")
  })
})
