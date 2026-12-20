import { readFileSync } from "node:fs"
import { join } from "node:path"
import * as tf from "@tensorflow/tfjs"
import { describe, expect, it } from "vitest"
import { fromLfm3Config, generateLfmModelJson } from "../../scripts/lfm-model-json/generate"
import fixture from "./__fixtures__/lfm3-tiny.json"
import { IncrementalActivations } from "./incremental-activations"
import { getWeightsFromSafetensors } from "./safetensors"
import "./layers"

// A tiny LFM3 with random weights (conv, full attention, sliding attention with a window of 4, conv) against the
// original PyTorch code, see ml-notebooks/lfm3_reference.py. Covers model.json, the mapping of the weights and the layers

const { tokens, config } = fixture
const numTokens = tokens.length

async function loadTiny() {
  const { modelTopology, weightsManifest } = generateLfmModelJson(
    fromLfm3Config(config, "lfm3-tiny", numTokens),
  )
  const file = readFileSync(join(import.meta.dirname, "__fixtures__/lfm3-tiny.safetensors"))
  const weightSpecs = weightsManifest.flatMap((group) => group.weights)
  const weightData = getWeightsFromSafetensors(new Uint8Array(file).buffer, weightSpecs, "lfm2")
  return tf.loadLayersModel(tf.io.fromMemory({ modelTopology, weightSpecs, weightData }))
}

const maxDiff = (a: tf.Tensor, b: tf.Tensor) => tf.tidy(() => a.sub(b).abs().max().dataSync()[0])

describe("LFM3 (tiny, vs. PyTorch)", async () => {
  const model = await loadTiny()
  const expected = tf.softmax(tf.tensor2d(fixture.logits)) // [T, vocab]

  it("should give the same probabilities for the whole text", () => {
    const probs = model.predict(tf.tensor2d([tokens], [1, numTokens], "int32")) as tf.Tensor
    expect(maxDiff(probs.squeeze([0]), expected)).toBeLessThan(1e-5)
  })

  // the text is longer than the sliding window: the cache is cut
  it.each([
    ["token by token", [1]],
    ["in chunks", [5]],
    ["a prompt, then token by token", [9, 1]],
    ["at once", [numTokens]],
  ])(
    "should give the same probabilities with the KV cache (%s)",
    (_name, [first, next = first]) => {
      const incremental = new IncrementalActivations(model, model.outputs)
      for (let end = first; ; end = Math.min(end + next, numTokens)) {
        const [probs] = incremental.update(tokens.slice(0, end), model.outputs)!
        expect(
          maxDiff(probs.reshape([-1]), expected.slice([end - 1], [1]).reshape([-1])),
        ).toBeLessThan(1e-5)
        if (end === numTokens) break
      }
      incremental.dispose()
    },
  )
})
