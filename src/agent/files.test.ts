import { describe, expect, it } from "vitest"
import { FileStore } from "./files"

describe("FileStore", () => {
  it.each(["/notes.txt", "./notes.txt", "a/../notes.txt", "../../notes.txt", " //notes.txt "])(
    "normalizes %j",
    (path) => {
      const files = new FileStore()
      expect(files.write(path, "a")).toEqual({ path: "notes.txt", chars: 1 })
      expect(files.read("notes.txt")).toBe("a")
      expect(files.has(path)).toBe(true)
    },
  )

  it.each(["", " ", "/", "..", "a/.."])("throws for the empty path %j", (path) => {
    expect(() => new FileStore().write(path, "a")).toThrow("path is empty")
  })

  it("appends, also to new files", () => {
    const files = new FileStore()
    files.append("a.txt", "a")
    expect(files.append("/a.txt", "b")).toEqual({ path: "a.txt", chars: 2 })
    expect(files.read("a.txt")).toBe("ab")
  })

  it("lists the files sorted by path, deletes and clears them", () => {
    const files = new FileStore()
    files.write("data/b.csv", "123")
    files.write("a.txt", "")
    expect(files.list()).toEqual([
      { path: "a.txt", chars: 0 },
      { path: "data/b.csv", chars: 3 },
    ])
    files.delete("/a.txt")
    expect(files.has("a.txt")).toBe(false)
    files.clear()
    expect(files.list()).toEqual([])
  })

  it("throws for missing files", () => {
    const files = new FileStore()
    const error = { name: "FileNotFoundError", message: "no such file: x.txt" }
    expect(() => files.read("/x.txt")).toThrow(expect.objectContaining(error))
    expect(() => files.delete("x.txt")).toThrow(expect.objectContaining(error))
  })

  it("limits the size of a file and of all files, without changes", () => {
    const files = new FileStore()
    const full = "x".repeat(100_000)
    for (let i = 0; i < 10; i++) files.write(`${i}.txt`, full)
    expect(() => files.append("0.txt", "x")).toThrow("file too large")
    expect(() => files.write("10.txt", "x")).toThrow("no space left")
    expect(files.read("0.txt")).toBe(full)
    expect(files.has("10.txt")).toBe(false)
    files.write("0.txt", full) // replaced, not added
  })
})
