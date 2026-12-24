import { describe, expect, it } from "vitest"
import { FileStore } from "./files"

describe("FileStore", () => {
  it.each(["/notes.txt", "./notes.txt", "a/../notes.txt", "../../notes.txt", " //notes.txt "])(
    "normalizes %j",
    async (path) => {
      const files = new FileStore()
      expect(files.write(path, "a")).toEqual({ path: "notes.txt", chars: 1 })
      expect(await files.read("notes.txt")).toBe("a")
      expect(files.has(path)).toBe(true)
    },
  )

  it.each(["", " ", "/", "..", "a/.."])("throws for the empty path %j", (path) => {
    expect(() => new FileStore().write(path, "a")).toThrow("path is empty")
  })

  it("appends, also to new files", async () => {
    const files = new FileStore()
    await files.append("a.txt", "a")
    expect(await files.append("/a.txt", "b")).toEqual({ path: "a.txt", chars: 2 })
    expect(await files.read("a.txt")).toBe("ab")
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

  it("throws for missing files", async () => {
    const files = new FileStore()
    const error = { name: "FileNotFoundError", message: "no such file: x.txt" }
    await expect(files.read("/x.txt")).rejects.toThrow(expect.objectContaining(error))
    expect(() => files.delete("x.txt")).toThrow(expect.objectContaining(error))
  })

  it("limits the size of a file and of all files, without changes", async () => {
    const files = new FileStore()
    const full = "x".repeat(1_000_000)
    for (let i = 0; i < 5; i++) files.write(`${i}.txt`, full)
    await expect(files.append("0.txt", "x")).rejects.toThrow("file too large")
    expect(() => files.write("5.txt", "x")).toThrow("no space left")
    expect(await files.read("0.txt")).toBe(full)
    expect(files.has("5.txt")).toBe(false)
    files.write("0.txt", full) // replaced, not added
  })

  it("has the files of a folder below those in memory", async () => {
    const files = new FileStore()
    const folder = new Map([
      ["a.txt", async () => "disk a"],
      ["src/b.txt", async () => "disk b"],
    ])
    files.write("c.txt", "c")
    files.mount({ name: "repo", files: folder })
    expect(files.paths()).toEqual(["a.txt", "c.txt", "src/b.txt"])
    expect(await files.read("./a.txt")).toBe("disk a")

    files.write("a.txt", "new")
    await files.append("src/b.txt", "!")
    expect(await files.read("a.txt")).toBe("new")
    expect(await files.read("src/b.txt")).toBe("disk b!")
    expect(files.paths()).toHaveLength(3)
    expect(files.list().map((f) => f.path)).toEqual(["a.txt", "c.txt", "src/b.txt"])
    expect(() => files.delete("a.txt")).toThrow("can't delete files of the user's folder")

    files.mount(undefined)
    expect(await files.read("a.txt")).toBe("new")
    files.mount({ name: "repo", files: folder })
    files.clear()
    expect(files.paths()).toEqual([])
    expect(folder.size).toBe(2)
  })

  it("doesn't append after an abort", async () => {
    const files = new FileStore()
    files.mount({ name: "repo", files: new Map([["a.txt", async () => "a"]]) })
    const controller = new AbortController()
    const promise = files.append("a.txt", "b", controller.signal)
    controller.abort()
    await expect(promise).rejects.toThrow()
    expect(files.list()).toEqual([])
  })
})
