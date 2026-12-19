import JSZip from "jszip"
import { expect, test } from "vitest"
import { files } from "@/agent/files"
import { zipFiles } from "./download-link"

test("zipFiles has all files with their folders", async () => {
  files.clear() // shared by all test files
  const contents = { "a.txt": "ä 🙂", "data/b c.csv": "x,y\n1,2", "empty.txt": "" }
  for (const [path, content] of Object.entries(contents)) files.write(path, content)

  const zip = await JSZip.loadAsync(await (await zipFiles()).arrayBuffer())
  for (const [path, content] of Object.entries(contents)) {
    expect(await zip.file(path)?.async("string")).toBe(content)
  }
  expect(Object.values(zip.files).filter((f) => !f.dir)).toHaveLength(3)
})
