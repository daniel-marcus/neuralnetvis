import { describe, expect, it } from "vitest"
import { FileStore } from "@/agent/files"
import { runPython } from "./python"

// in its own file to run in parallel: takes longer than the time limit of the code

describe("runPython with a mounted folder", () => {
  it("reads files of a folder and changes them only in memory", async () => {
    const files = new FileStore()
    // slow, but the time limit is only for the code
    const read = async () => {
      await new Promise((resolve) => setTimeout(resolve, 6000))
      return "disk"
    }
    files.mount({ name: "repo", files: new Map([["src/a.txt", read]]) })
    const code = `
import os
with open('src/a.txt', 'a') as f:
  f.write('!')
try:
  os.remove('src/a.txt')
except PermissionError as e:
  print('denied')
print(os.listdir('src'), open('src/a.txt').read())`
    expect(await runPython(code, { files })).toEqual({ output: "denied\n['a.txt'] disk!\n" })
  }, 15_000)
})
