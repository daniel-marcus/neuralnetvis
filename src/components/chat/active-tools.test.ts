import { describe, expect, it } from "vitest"
import { BROWSER_MODELS } from "@/store/chat"
import { getActiveTools } from "./active-tools"

const [LFM2, LFM3] = BROWSER_MODELS.map((m) => m.name)
const FILE_TOOLS = ["list_files", "search_files", "read_file", "write_file", "edit_file"]
const getNames = (modelName: string, switches = {}) =>
  getActiveTools(modelName, switches).map((t) => t.name)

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
})
