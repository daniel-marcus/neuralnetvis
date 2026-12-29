import { beforeEach, describe, expect, it, vi } from "vitest"
import { FileStore } from "@/agent/files"
import { runBash } from "./bash"

let files: FileStore
const run = (command: string, signal?: AbortSignal) => runBash(command, files, signal)

beforeEach(() => {
  files = new FileStore()
})

describe("runBash", () => {
  it("reads and changes files", async () => {
    files.write("src/a.ts", "foo\n")
    files.write("b.txt", "foo bar\n")
    expect(await run("rg -l foo | sort")).toBe("b.txt\nsrc/a.ts")
    expect(await run("echo **/*.ts")).toBe("src/a.ts")
    expect(await run("sed -i s/foo/baz/ src/a.ts; mkdir lib; echo ü > lib/c.txt; rm b.txt")).toBe(
      "(no output)",
    )
    expect(files.entries()).toEqual([
      ["lib/c.txt", "ü\n"],
      ["src/a.ts", "baz\n"],
    ])
  })

  it("moves, copies and links files", async () => {
    for (const path of ["a.txt", "b.txt", "c.txt", "d.txt"]) files.write(path, path)
    await run("mv a.txt b.txt; cp c.txt e.txt; ln d.txt f.txt; ln -s d.txt g.txt")
    expect(Object.fromEntries(files.entries())).toEqual({
      "b.txt": "a.txt",
      "c.txt": "c.txt",
      "d.txt": "d.txt",
      "e.txt": "c.txt",
      "f.txt": "d.txt",
    })
  })

  it("keeps the indentation of heredocs", async () => {
    await run("cat > a.py <<'EOF'\nif x:\n    y()\nEOF")
    expect(await files.read("a.py")).toBe("if x:\n    y()\n")
  })

  it("reads files of a folder only when needed and never deletes them", async () => {
    const readA = vi.fn(async () => "a")
    const readB = vi.fn(async () => "b")
    const readBad = async () => {
      throw new Error("not a text file")
    }
    const folderFiles = new Map<string, () => Promise<string>>([
      ["a.txt", readA],
      ["src/b.txt", readB],
      ["bad.txt", readBad],
    ])
    files.mount({ name: "repo", files: folderFiles })
    expect(await run("find . -name '*.txt' | wc -l; cat a.txt")).toMatch(/^\s*3\na$/)
    expect(readB).not.toHaveBeenCalled()
    expect(files.list()).toEqual([]) // nothing has changed
    expect(await run("rm a.txt")).toBe("(can't delete files of the user's folder: a.txt)")
    expect(await run("cat bad.txt")).toContain("(can't read bad.txt: not a text file)")
    await run("echo new > src/b.txt")
    expect(files.entries()).toEqual([["src/b.txt", "new\n"]])
  })

  it("returns errors and exit codes", async () => {
    files.write("a.txt", "a")
    expect(await run("grep x a.txt")).toBe("(exit code 1)")
    expect(await run("git status")).toBe("bash: git: command not found\n(exit code 127)")
    expect(await run("gzip a.txt")).toContain("gzip: command not found") // needs Node
    expect(await run("if")).toContain("syntax error")
    expect(await run("while true; do :; done")).toContain("too many")
  })

  it("cuts long output", async () => {
    const output = await run("seq 1 5000")
    expect(output).toContain("... (truncated, 23892 characters in total, use head")
    expect(output.length).toBeLessThan(2200)
  })

  it("doesn't change files when aborted", async () => {
    const controller = new AbortController()
    files.mount({
      name: "repo",
      files: new Map([
        [
          "a.txt",
          async () => {
            controller.abort()
            return "a"
          },
        ],
      ]),
    })
    await expect(run("echo x > b.txt; cat a.txt; echo y", controller.signal)).rejects.toThrow()
    expect(files.list()).toEqual([])
  })

  it("can search large folders", async () => {
    const paths = Array.from({ length: 10_000 }, (_, i) => `src/${i % 100}/${i}.ts`)
    files.mount({ name: "repo", files: new Map(paths.map((p) => [p, async () => "foo\n"])) })
    expect(await run("rg -l foo | wc -l")).toMatch(/^\s*10000$/)
    expect(await run("grep -rl foo . | wc -l")).toMatch(/^\s*10000$/)
  })
})
