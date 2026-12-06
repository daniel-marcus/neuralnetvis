import util from "node:util"
import "fake-indexeddb/auto"
import "@tensorflow/tfjs-node"
import { beforeEach, vi } from "vitest"
import { readFile } from "node:fs/promises"
import { join } from "node:path"

// @tensorflow/tfjs-node uses util functions that were removed in Node 23
// (only called at runtime, so adding them after the import is in time)
Object.assign(util, { isNullOrUndefined: (x: unknown) => x == null, isArray: Array.isArray })

// deterministic randomness: tfjs initializers and random ops are seeded from Math.random
// reseeded per test, so a test gets the same values no matter which other tests run
function mulberry32(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), seed | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const seedRandom = () => void (Math.random = mulberry32(42))
seedRandom() // for module-level code of the test files
beforeEach(seedRandom)

// fake fetch: read assets from local public folder to make tests run without dev server
vi.stubGlobal("fetch", async (url: string) => {
  const patchedPath = join(process.cwd(), "public", url.replace(/^\//, ""))
  const data = await readFile(patchedPath)
  const contentType = url.endsWith(".json") ? "application/json" : "application/octet-stream"
  return new Response(Uint8Array.from(data), {
    headers: {
      "Content-Length": data.length.toString(),
      "Content-Type": contentType,
    },
  })
})
