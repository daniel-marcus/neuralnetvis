import { describe, expect, it } from "vitest"
import { scanFolder } from "./folder"

type Tree = { [name: string]: string | Uint8Array<ArrayBuffer> | Tree }

// as returned by showDirectoryPicker
function createHandle(name: string, tree: Tree): FileSystemDirectoryHandle {
  const entries = Object.entries(tree).map(([key, value]) => {
    if (typeof value !== "string" && !(value instanceof Uint8Array)) {
      return [key, createHandle(key, value)]
    }
    return [key, { kind: "file", name: key, getFile: async () => new File([value], key) }]
  })
  const handle = {
    kind: "directory",
    name,
    async *entries() {
      yield* entries
    },
  }
  return handle as unknown as FileSystemDirectoryHandle
}

const scan = (tree: Tree) => scanFolder(createHandle("repo", tree))
const getPaths = async (tree: Tree) => [...(await scan(tree)).files.keys()].toSorted()

describe("scanFolder", () => {
  it("finds text files in all directories, without secrets and dependencies", async () => {
    const tree = {
      ".git": { config: "" },
      node_modules: { a: { "index.js": "" } },
      ".env": "KEY=1",
      ".env.local": "KEY=1",
      ".env.example": "KEY=",
      "server.pem": "",
      "logo.PNG": "",
      "a.txt": "",
      src: { "b.ts": "", ".env": "", lib: { "u\u0308.ts": "" } },
    }
    expect(await getPaths(tree)).toEqual([".env.example", "a.txt", "src/b.ts", "src/lib/\u00fc.ts"])
  })

  it("follows all .gitignore files, but never shows secrets", async () => {
    const tree = {
      ".gitignore": "/dist\n*.log\n!.env",
      ".env": "",
      "a.log": "",
      dist: { "a.js": "" },
      src: {
        ".gitignore": "!keep.log\n/tmp/",
        "a.log": "",
        "keep.log": "",
        dist: { "b.js": "" },
        tmp: { "c.js": "" },
      },
      tmp: { "d.js": "" },
    }
    expect(await getPaths(tree)).toEqual([
      ".gitignore",
      "src/.gitignore",
      "src/dist/b.js",
      "src/keep.log",
      "tmp/d.js",
    ])
  })

  it("reads text with normalized line breaks, rejects anything else", async () => {
    const { files } = await scan({
      "a.txt": "a\r\nb",
      "b.dat": new Uint8Array([0x89, 0x50]),
      "c.txt": "x".repeat(1_000_001),
    })
    expect(await files.get("a.txt")!()).toBe("a\nb")
    await expect(files.get("b.dat")!()).rejects.toThrow("not a text file")
    await expect(files.get("c.txt")!()).rejects.toThrow("file too large")
  })

  it("stops after too many files, the deepest are missing", async () => {
    const many = Object.fromEntries(Array.from({ length: 10_000 }, (_, i) => [`${i}.txt`, ""]))
    const folder = await scan({ src: many, "z.txt": "" })
    expect(folder.isIncomplete).toBe(true)
    expect(folder.files.size).toBe(10_000)
    expect(folder.files.has("z.txt")).toBe(true)
  })
})
