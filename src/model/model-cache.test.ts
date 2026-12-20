import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { removeOldVersions } from "./model-cache"
import { getModelDef } from "./models"

const ORIGIN = "http://localhost"
const OLD_LFM2 =
  "https://huggingface.co/LiquidAI/LFM2.5-350M/resolve/9e6c6cc/model.safetensors?v=1.0"

describe("removeOldVersions", () => {
  let urls: Set<string>

  beforeEach(() => {
    urls = new Set()
    const cache = {
      keys: async () => [...urls].map((url) => ({ url })),
      delete: async ({ url }: { url: string }) => urls.delete(url),
    }
    vi.stubGlobal("caches", { open: async () => cache })
    vi.stubGlobal("location", { href: `${ORIGIN}/` })
  })
  // not unstubAllGlobals: vitest.setup.ts stubs fetch for all tests
  afterEach(() => {
    Reflect.deleteProperty(globalThis, "caches")
    Reflect.deleteProperty(globalThis, "location")
  })

  it("should remove old versions and safetensors files that no model uses anymore", async () => {
    const [lfm2, gpt2] = [getModelDef("lfm2.5-350m")!, getModelDef("gpt2")!]
    const lfm3 = getModelDef("lfm3-1.7b")!
    const current = [
      `${ORIGIN}${lfm2.path}?v=${lfm2.version}`,
      `${lfm2.safetensors!.url}?v=${lfm2.version}`,
      `${gpt2.safetensors!.url}?v=${gpt2.version}`, // another model
      `${lfm3.tokenizerUrl}?v=${lfm3.version}`,
      `${ORIGIN}/models/mnist/weights.bin?v=1.0`,
    ]
    const oldTokenizer =
      "https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/123/tokenizer.json?v=1.0"
    urls = new Set([...current, `${ORIGIN}${lfm2.path}?v=1.0`, OLD_LFM2, oldTokenizer])
    await removeOldVersions(lfm2)
    expect([...urls]).toEqual(current)
  })
})
