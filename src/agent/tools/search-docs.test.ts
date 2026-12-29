import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { files } from "../files"
import { readFile } from "./files"
import { searchDocs } from "./search-docs"

beforeEach(() => files.clear()) // shared by all test files
afterEach(() => files.clear()) // a mounted folder would make tools of other test files ask for network access

const search = async (query: unknown, signal?: AbortSignal) =>
  String(await searchDocs.run({ query }, signal))

describe("search_docs", () => {
  it("returns passages with their heading and offset, only from documents", async () => {
    files.write("docs/setup.md", "# Setup\n## Docker\nUse port 80.\n## Local\nRun it.\n")
    files.write("docker.ts", "docker port")
    const result = await search("docker port")
    expect(result).toBe("docs/setup.md > Setup > Docker (offset 18):\nUse port 80.")
    const text = await readFile.run({ path: "docs/setup.md", offset: 18 })
    expect(text).toMatch(/^Use port 80/)
  })

  it("has the passages in the order of the documents", async () => {
    files.write("b.txt", "port port")
    files.write("a.txt", "port and more")
    files.write("c.txt", "other")
    expect((await search("port")).match(/^\w\.txt/gm)).toEqual(["a.txt", "b.txt"])
  })

  it("leaves out passages that match much worse than the best one", async () => {
    files.write("a.txt", "docker port mapping")
    for (let i = 0; i < 5; i++) files.write(`${i}.txt`, "mapping")
    expect((await search("docker port mapping")).match(/^\w\.txt/gm)).toEqual(["a.txt"])
  })

  it("limits the number and the length of the passages", async () => {
    for (let i = 0; i < 9; i++) files.write(`${i}.txt`, "port")
    expect((await search("port")).match(/^\d\.txt/gm)).toHaveLength(6)
    for (let i = 0; i < 9; i++) files.write(`${i}.txt`, "port ".repeat(190))
    expect((await search("port")).match(/^\d\.txt/gm)).toHaveLength(4)
  })

  it("tells what it can't find", async () => {
    files.write("a.txt", "docker")
    expect(await search("docker podman")).toContain('(not found in any document: "podman".')
    expect(await search("podman")).toMatch(/^\(no matches in 1 document\. Try other words/)
    const read = () => Promise.reject(new Error("not a text file"))
    files.mount({ name: "repo", files: new Map([["b.txt", read]]) })
    expect(await search("docker")).toContain("(1 files could not be searched (not readable))")
  })

  it("throws without a query or documents, or if it is aborted", async () => {
    await expect(search("foo")).rejects.toThrow("there are no .md or .txt files")
    await expect(search(" ")).rejects.toThrow("query is missing")
    files.write("a.txt", "foo")
    await expect(search("foo", AbortSignal.abort())).rejects.toThrow("aborted")
  })
})
