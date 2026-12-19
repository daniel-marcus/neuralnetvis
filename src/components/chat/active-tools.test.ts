import { describe, expect, it } from "vitest"
import { BROWSER_MODEL } from "@/store/chat"
import { getActiveTools } from "./active-tools"

const FILE_TOOLS = ["list_files", "read_file", "write_file", "edit_file"]
const getNames = (modelName: string, switches = {}) =>
  getActiveTools(modelName, switches).map((t) => t.name)

describe("getActiveTools", () => {
  it("has file tools only for models with a large context by default", () => {
    expect(getNames("qwen3:8b")).toEqual(expect.arrayContaining(["run_python", ...FILE_TOOLS]))
    const names = getNames(BROWSER_MODEL.name)
    expect(names).toContain("run_python")
    expect(names.filter((n) => FILE_TOOLS.includes(n))).toEqual([])
  })

  it("prefers the switches of the user, for all models", () => {
    const switches = { write_file: true, run_python: false }
    for (const name of ["qwen3:8b", BROWSER_MODEL.name]) {
      expect(getNames(name, switches)).toContain("write_file")
      expect(getNames(name, switches)).not.toContain("run_python")
    }
  })
})
