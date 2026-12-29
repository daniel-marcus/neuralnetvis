import { afterEach, describe, expect, it } from "vitest"
import { files } from "@/agent/files"
import { BROWSER_MODELS } from "@/store/chat"
import { getActiveTools } from "./active-tools"

const [LFM2, LFM3, GPT2] = BROWSER_MODELS.map((m) => m.name)
const FILE_TOOLS = ["list_files", "search_files", "read_file", "write_file", "edit_file"]
const getNames = (modelName: string, switches = {}) =>
  getActiveTools(modelName, switches).map((t) => t.name)

afterEach(() => files.clear()) // shared by all test files

describe("getActiveTools", () => {
  it("has file tools only for models with a large context by default", () => {
    for (const name of ["qwen3:8b", LFM3]) {
      expect(getNames(name)).toEqual(expect.arrayContaining(["run_python", ...FILE_TOOLS]))
    }
    const names = getNames(LFM2)
    expect(names).toContain("run_python")
    expect(names.filter((n) => FILE_TOOLS.includes(n))).toEqual([])
  })

  it("has experimental tools only if they are switched on", () => {
    expect(getNames("qwen3:8b")).not.toContain("bash")
    expect(getNames("qwen3:8b", { bash: true })).toContain("bash")
  })

  it("prefers the switches of the user, for all models", () => {
    const switches = { write_file: true, run_python: false }
    for (const name of ["qwen3:8b", LFM2, LFM3]) {
      expect(getNames(name, switches)).toContain("write_file")
      expect(getNames(name, switches)).not.toContain("run_python")
    }
  })

  it("has no tools for models that only continue a text", () => {
    expect(getNames(GPT2, { run_python: true, bash: true })).toEqual([])
  })

  it("has search_docs only with documents of the user", () => {
    files.write("notes.txt", "of the model")
    expect(getNames(LFM3)).not.toContain("search_docs")
    files.clear()
    const mount = (path: string) =>
      files.mount({ name: "repo", files: new Map([[path, async () => ""]]) })
    mount("a.ts")
    expect(getNames(LFM3, { search_docs: true })).not.toContain("search_docs")
    mount("docs/README.md")
    expect(getNames(LFM3)).toContain("search_docs")
    expect(getNames(LFM2)).not.toContain("search_docs")
    expect(getNames(LFM3, { search_docs: false })).not.toContain("search_docs")
  })
})
