// Writes model.json of an LFM3 model (layers, names and shapes of the weights) from its config on Hugging Face
// Usage: pnpm lfm-model-json <repo> <revision> <outDir>, e.g.
// pnpm lfm-model-json LiquidAI/LFM3-1.7B f72dfe953f534820b0cbbbff63b003fd2d43ced5 public/models/lfm3-1.7b
import { mkdir, writeFile } from "node:fs/promises"
import { basename, join } from "node:path"
import {
  fromLfm3Config,
  generateLfmModelJson,
  type Lfm3HfConfig,
} from "./lfm-model-json/generate.ts"

// input length of the visualization, as for LFM2.5 (the chat also runs longer texts, see IncrementalActivations)
const SEQ_LEN = 256

const [repo, revision, outDir] = process.argv.slice(2)
if (!repo || !revision || !outDir) {
  console.error("Usage: pnpm lfm-model-json <repo> <revision> <outDir>")
  process.exit(1)
}

const url = `https://huggingface.co/${repo}/resolve/${revision}/config.json`
const response = await fetch(url)
if (!response.ok) throw new Error(`${url}: ${response.status}`)
const hfConfig = (await response.json()) as Lfm3HfConfig
const modelJson = generateLfmModelJson(fromLfm3Config(hfConfig, basename(outDir), SEQ_LEN))
await mkdir(outDir, { recursive: true })
await writeFile(join(outDir, "model.json"), JSON.stringify(modelJson))
const weights = modelJson.weightsManifest.flatMap((group) => group.weights)
const numParams = weights.reduce((sum, w) => sum + w.shape.reduce((a, b) => a * b, 1), 0)
console.log(`${weights.length} weights, ${numParams.toLocaleString("en")} params -> ${outDir}`)
