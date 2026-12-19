import { describe, expect, it } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { RotaryGroupQueryAttention } from "@/model/layers/rotary-group-query-attention"
import { TfjsTokenModel } from "./tfjs"

const vocabSize = 11
const config = { headDim: 4, numQueryHeads: 2, numKeyValueHeads: 1 }

function createModel(length = 8) {
  const inp = tf.input({ shape: [length], dtype: "int32" })
  const x = tf.layers.embedding({ inputDim: vocabSize, outputDim: 8 }).apply(inp)
  const attention = RotaryGroupQueryAttention.constructorFunc(config)
  const h = attention.apply([x, x] as tf.SymbolicTensor[], { useCausalMask: true })
  const out = tf.layers.dense({ units: vocabSize, activation: "softmax" }).apply(h)
  return tf.model({ inputs: inp, outputs: out as tf.SymbolicTensor })
}

const length = 300 // longer than a prefill chunk and the model input
const text = Array.from({ length }, (_, i) => (i * i + 3) % vocabSize)

async function generate(model: TfjsTokenModel, prompt: number[], maxTokens: number) {
  const tokens: number[] = []
  for await (const token of model.generate(prompt, { maxTokens })) tokens.push(token)
  return tokens
}

describe("TfjsTokenModel", () => {
  const model = createModel()
  const longModel = createModel(length + 4)
  longModel.setWeights(model.getWeights())

  it("generates the most likely tokens, the same as full forward passes", async () => {
    const tokenModel = new TfjsTokenModel(model)
    const tokens = [...text, ...(await generate(tokenModel, text, 4))]
    const predicted = tf.tidy(() => {
      const probs = longModel.predict(tf.tensor2d([tokens], undefined, "int32")) as tf.Tensor
      return probs.argMax(-1).dataSync()
    })
    expect(tokens.slice(length)).toEqual(Array.from(predicted.slice(length - 1, length + 3)))
  })

  it("keeps the tokens in the cache until the text changes", async () => {
    const tokenModel = new TfjsTokenModel(model)
    const next = await generate(tokenModel, text, 2)
    const continued = [...text, ...next, 5]
    expect(tokenModel.countCached(continued)).toBe(length + 1) // not the last generated one
    expect(tokenModel.countCached([1, ...text])).toBe(0)
    expect(tokenModel.countCached(text.slice(0, 10))).toBe(0)
    const answer = await generate(tokenModel, continued, 3)
    tokenModel.reset()
    expect(tokenModel.countCached(continued)).toBe(0)
    expect(await generate(tokenModel, continued, 3)).toEqual(answer)
  })

  it("stops when aborted, during the prompt and the answer", async () => {
    const tokenModel = new TfjsTokenModel(model)
    const controller = new AbortController()
    const tokens: number[] = []
    for await (const token of tokenModel.generate(text, { signal: controller.signal })) {
      tokens.push(token)
      if (tokens.length === 2) controller.abort()
    }
    expect(tokens).toHaveLength(2)
    const prefill = new AbortController()
    tokenModel.reset()
    const next = tokenModel.generate(text, { signal: prefill.signal }).next()
    prefill.abort()
    expect((await next).done).toBe(true)
    expect(tokenModel.countCached(text)).toBeLessThan(length) // after the first chunk
  })
})
