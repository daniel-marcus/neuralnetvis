import { describe, expect, it } from "vitest"
import { addUserFile, attachFiles, findMentions } from "./attachments"
import { FileStore } from "./files"

const TOOLS = ["read_file", "run_python"]

describe("addUserFile", () => {
  it("makes names mentionable", async () => {
    const files = new FileStore()
    const add = async (name: string) => (await addUserFile(files, new File([name], name))).path
    expect(await add("my data (1).csv")).toBe("my-data-1-.csv")
    expect(await add("u\u0308ber.txt")).toBe("\u00fcber.txt")
    expect(await add(".env")).toBe(".env")
  })

  it("never replaces another file, but recognizes the same one", async () => {
    const files = new FileStore()
    const add = async (content: string) =>
      (await addUserFile(files, new File([content], "a.csv"))).path
    expect(await add("1")).toBe("a.csv")
    expect(await add("2")).toBe("a-2.csv")
    expect(await add("3")).toBe("a-3.csv")
    expect(await add("2")).toBe("a-2.csv")
    expect(await files.read("a.csv")).toBe("1")
  })

  it("normalizes line breaks", async () => {
    const files = new FileStore()
    await addUserFile(files, new File(["a\r\nb"], "a.txt"))
    expect(await files.read("a.txt")).toBe("a\nb")
  })

  it("rejects binary and too large files", async () => {
    const files = new FileStore()
    const add = (part: BlobPart) => addUserFile(files, new File([part], "a.png"))
    await expect(add(new Uint8Array([0x89, 0x50]))).rejects.toThrow("not a text file")
    await expect(add("a\0b")).rejects.toThrow("not a text file")
    await expect(add("x".repeat(1_000_001))).rejects.toThrow("file too large")
    await expect(add("x".repeat(4_000_000))).rejects.toThrow("file too large")
    expect(files.list()).toEqual([])
  })
})

describe("findMentions", () => {
  it("finds existing files, without the end of a sentence", () => {
    const files = new FileStore()
    files.write("a.txt", "")
    expect(findMentions("@a.txt or @b.txt, (@a.txt).", files)).toEqual([
      { path: "a.txt", start: 0, end: 6 },
      { path: "a.txt", start: 19, end: 25 },
    ])
    expect(findMentions("@a.txt.", files)).toEqual([{ path: "a.txt", start: 0, end: 6 }])
  })
})

describe("attachFiles", () => {
  const files = new FileStore()
  files.write("small.txt", "hello")
  files.write("dir/large.csv", "a,b\n" + "1,2\n".repeat(1000))

  it("keeps texts without known files", async () => {
    for (const text of ["hi", "@nope.txt", "me@small.txt", "small.txt", "@", "@/"]) {
      expect(await attachFiles(text, files, TOOLS)).toBe(text)
    }
  })

  it("adds small files completely and only once", async () => {
    const text = "Compare (@small.txt) with @small.txt."
    expect(await attachFiles(text, files, TOOLS)).toBe(
      `${text}\n\n[Attached file: small.txt, 5 characters]\nhello`,
    )
  })

  it("adds the first lines of larger files and the active tools to read them", async () => {
    const start = "@dir/large.csv\n\n[Attached file: dir/large.csv, 4004 characters. Use "
    const end = " to read it, it starts with:]\na,b\n1,2\n1,2\n1,2\n1,2..."
    const attach = (tools: string[]) => attachFiles("@dir/large.csv", files, tools)
    expect(await attach(TOOLS)).toBe(`${start}read_file or run_python${end}`)
    expect(await attach(["run_python", "get_current_time"])).toBe(`${start}run_python${end}`)
  })

  it("adds more of them without such tools", async () => {
    const message = await attachFiles("@dir/large.csv", files, ["get_current_time"])
    expect(message).toContain("Only the first 2000 are shown")
    expect(message.length).toBeGreaterThan(2000)
    expect(message.length).toBeLessThan(2200)
  })

  it("limits the size of all files together", async () => {
    const many = new FileStore()
    const names = Array.from({ length: 10 }, (_, i) => `${i}.txt`)
    for (const name of names) many.write(name, "x".repeat(900))
    const text = names.map((name) => `@${name}`).join(" ")
    expect((await attachFiles(text, many, [])).length).toBeLessThan(5000)
  })

  it("tells why a file of a folder can't be read", async () => {
    const store = new FileStore()
    const read = () => Promise.reject(new Error("not a text file"))
    store.mount({ name: "repo", files: new Map([["a.dat", read]]) })
    expect(await attachFiles("@a.dat", store, TOOLS)).toBe(
      "@a.dat\n\n[Attached file: a.dat, can't be read: not a text file]",
    )
  })
})
