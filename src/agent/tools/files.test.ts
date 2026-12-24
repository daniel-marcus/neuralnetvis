import { beforeEach, describe, expect, it } from "vitest"
import { files } from "../files"
import { ToolOutput } from "../tool-output"
import { editFile, listFiles, readFile, writeFile } from "./files"

beforeEach(() => files.clear()) // shared by all test files

describe("file tools", () => {
  it("write, append, read and list", async () => {
    expect(writeFile.run({ path: "/a.txt", content: "a" })).toEqual({ path: "a.txt", chars: 1 })
    writeFile.run({ path: "a.txt", content: "b" })
    await writeFile.run({ path: "a.txt", content: "c", append: true })
    expect(await readFile.run({ path: "a.txt" })).toBe("bc")
    expect(listFiles.run({})).toEqual({ files: ["a.txt"] })
  })

  it("cut long files, the rest can be read with an offset", async () => {
    files.write("a.txt", "x".repeat(2000))
    expect(await readFile.run({ path: "a.txt" })).toHaveLength(2000)
    await files.append("a.txt", "yy")
    const cut = `${"x".repeat(2000)}... (truncated, 2002 characters in total, continue with offset 2000)`
    expect(await readFile.run({ path: "a.txt" })).toBe(cut)
    expect(await readFile.run({ path: "a.txt", offset: 2000 })).toBe("yy")
    expect(await readFile.run({ path: "a.txt", offset: "2001" })).toBe("y")
  })

  it("throw for invalid offsets", async () => {
    files.write("a.txt", "abc")
    for (const offset of [-1, 1.5, "x"]) {
      await expect(readFile.run({ path: "a.txt", offset })).rejects.toThrow(
        `invalid offset: ${offset}`,
      )
    }
    const error = "offset is after the end (3 characters in total)"
    await expect(readFile.run({ path: "a.txt", offset: 3 })).rejects.toThrow(error)
    files.write("empty.txt", "")
    expect(await readFile.run({ path: "empty.txt", offset: 0 })).toBe("")
  })

  it("edit a part of a file", async () => {
    files.write("a.txt", "one two three")
    const edit = (old_text: unknown, new_text: unknown) =>
      editFile.run({ path: "/a.txt", old_text, new_text })
    const output = (await edit("two", "$& 2")) as ToolOutput // no replacement patterns
    expect(output).toBeInstanceOf(ToolOutput)
    expect(output.result).toEqual({ path: "a.txt", chars: 14 })
    expect(output.diff).toEqual([
      [
        { type: "remove", number: 1, text: "one two three" },
        { type: "add", number: 1, text: "one $& 2 three" },
      ],
    ])
    expect(await files.read("a.txt")).toBe("one $& 2 three")
    await edit(" $& 2", "")
    expect(await files.read("a.txt")).toBe("one three")
  })

  it("don't edit without a single match", async () => {
    files.write("a.txt", "aaa b")
    const edit = (args: object) => editFile.run({ path: "a.txt", new_text: "x", ...args })
    await expect(edit({ old_text: "c" })).rejects.toThrow("old_text not found")
    await expect(edit({ old_text: "aa" })).rejects.toThrow("old_text occurs more than once") // overlapping
    await expect(edit({ old_text: "" })).rejects.toThrow("old_text is empty")
    await expect(edit({ old_text: "b", new_text: "b" })).rejects.toThrow(
      "old_text and new_text are the same",
    )
    await expect(edit({})).rejects.toThrow("old_text is missing")
    await expect(edit({ old_text: "b", new_text: undefined })).rejects.toThrow(
      "new_text is missing",
    )
    await expect(edit({ path: "b.txt", old_text: "b" })).rejects.toThrow("no such file: b.txt")
    expect(await files.read("a.txt")).toBe("aaa b")
  })

  it("accept empty content and objects", async () => {
    expect(writeFile.run({ path: "a.txt", content: "" })).toEqual({ path: "a.txt", chars: 0 })
    writeFile.run({ path: "a.json", content: { a: 1 } })
    expect(await files.read("a.json")).toBe('{\n  "a": 1\n}')
  })

  it("throw for missing arguments and files", async () => {
    expect(() => writeFile.run({ content: "a" })).toThrow("path is missing")
    expect(() => writeFile.run({ path: "a.txt" })).toThrow("content is missing")
    await expect(readFile.run({})).rejects.toThrow("path is missing")
    await expect(readFile.run({ path: "a.txt" })).rejects.toThrow("no such file: a.txt")
  })

  it("list large folders by level", () => {
    for (let i = 0; i < 100; i++) files.write(`src/lib/${i}.ts`, "")
    files.write("src/index.ts", "")
    files.write("a.txt", "")
    const note = "list a directory to see its files"
    expect(listFiles.run({})).toEqual({ files: ["src/ (101 files)", "a.txt"], note })
    expect(listFiles.run({ path: "./src" })).toEqual({
      files: ["src/lib/ (100 files)", "src/index.ts"],
      note,
    })
    const { files: entries, note: cutNote } = listFiles.run({ path: "src/lib/" }) as {
      files: string[]
      note: string
    }
    expect(entries).toHaveLength(60)
    expect(cutNote).toContain("only the first 60 of 100")
    expect(() => listFiles.run({ path: "sr" })).toThrow("no such directory: sr")
    expect(() => listFiles.run({ path: "a.txt" })).toThrow("not a directory: a.txt")
  })

  it("list files that match a pattern", () => {
    const paths = ["a.test.ts", "a.ts", "lib/src/c.ts", "src/b.test.ts", "src/lib/c.ts"]
    for (const path of paths) files.write(path, "")
    const list = (pattern: string, path?: string) => listFiles.run({ pattern, path })
    expect(list("*.test.ts")).toEqual({ files: ["a.test.ts", "src/b.test.ts"] })
    expect(list("src/**/*.ts")).toEqual({ files: ["src/b.test.ts", "src/lib/c.ts"] })
    expect(list("./*.ts")).toEqual({ files: ["a.test.ts", "a.ts"] })
    expect(list("lib/*.ts", "src")).toEqual({ files: ["src/lib/c.ts"] }) // relative to the path
    expect(list(" ")).toEqual({ files: paths })
    expect(list("*.css")).toEqual({ files: [], note: "no matching files" })
    expect(() => list("*.{ts,tsx}")).toThrow("invalid pattern: *.{ts,tsx}")
    expect(() => list("!*.ts")).toThrow("invalid pattern: !*.ts")
  })

  it("cut long lists of matches", () => {
    for (let i = 0; i < 100; i++) files.write(`src/${i}.ts`, "")
    files.write("a.txt", "")
    const { files: matches, note } = listFiles.run({ pattern: "*.ts" }) as {
      files: string[]
      note: string
    }
    expect(matches).toHaveLength(60)
    expect(note).toContain("only the first 60 of 100 files")
  })
})
