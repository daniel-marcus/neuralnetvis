import { describe, expect, it, vi } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { RotaryGroupQueryAttention } from "@/model/layers/rotary-group-query-attention"
import { TokenWindow } from "@/model/token-window"
import { getChunkEnd, getTappedChunk, pickToken, TfjsTokenModel } from "./tfjs"

const vocabSize = 11
const config = { headDim: 4, numQueryHeads: 2, numKeyValueHeads: 1 }

function createModel(length = 8) {
  const inp = tf.input({ shape: [length], dtype: "int32" })
  const x = tf.layers.embedding({ inputDim: vocabSize, outputDim: 8 }).apply(inp)
  const attention = RotaryGroupQueryAttention.constructorFunc(config)
  const h = attention.apply([x, x] as tf.SymbolicTensor[], { useCausalMask: true })
  // with a softmax layer: the model runs up to the logits
  const logits = tf.layers.dense({ units: vocabSize }).apply(h)
  const out = tf.layers.activation({ activation: "softmax" }).apply(logits)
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

  it("replays the last text for a new tap and keeps the state", async () => {
    const tokenModel = new TfjsTokenModel(model)
    const prompt = text.slice(0, 200)
    const tokens: number[] = []
    for await (const t of tokenModel.generate(prompt, { maxTokens: 60, keepPrompt: true }))
      tokens.push(t)
    const all = [...prompt, ...tokens]
    const positions: number[] = []
    tokenModel.setTap({
      outputs: [model.layers[1].output as tf.SymbolicTensor],
      onRows: ({ start, rows }) => {
        for (let i = 0; i < rows[0].shape[1]!; i++) positions.push(start + i)
      },
      numPositions: 100,
      chunkSize: 32,
    })
    await tokenModel.replay(undefined, 100) // too long
    expect(positions).toEqual([])
    const controller = new AbortController()
    const interrupted = tokenModel.replay(controller.signal)
    controller.abort()
    await interrupted
    expect(tokenModel.countCached(all)).toBeLessThan(all.length - 1)
    positions.length = 0
    await tokenModel.replay() // the whole text again
    const numCached = all.length - 1
    expect(positions).toEqual(Array.from({ length: 100 }, (_, i) => numCached - 100 + i))
    expect(tokenModel.countCached(all)).toBe(numCached)
    expect(tokenModel.countCached([...prompt, (tokens[0] + 1) % vocabSize])).toBe(prompt.length)
  })

  it("clears the tap with the text, also a new tap without a text", async () => {
    const tokenModel = new TfjsTokenModel(model)
    await generate(tokenModel, text, 2)
    const createTap = () => ({
      outputs: [model.layers[1].output as tf.SymbolicTensor],
      onRows: vi.fn(),
      clear: vi.fn(),
      numPositions: 100,
      chunkSize: 32,
    })
    const tap = createTap()
    tokenModel.setTap(tap)
    const controller = new AbortController()
    const interrupted = tokenModel.replay(controller.signal)
    controller.abort()
    tokenModel.reset()
    await interrupted
    expect(tap.clear).toHaveBeenCalledOnce()
    expect(tokenModel.countCached(text)).toBe(0)

    const newTap = createTap()
    tokenModel.setTap(newTap)
    await tokenModel.replay() // not the text of the interrupted one
    expect(newTap.onRows).not.toHaveBeenCalled()
    expect(newTap.clear).toHaveBeenCalledOnce()
  })

  it("continues from a kept prompt, also after another answer", async () => {
    const tokenModel = new TfjsTokenModel(model)
    const run = async (prompt: number[], keepPrompt: boolean) => {
      const tokens: number[] = []
      const options = { maxTokens: 3, keepPrompt }
      for await (const token of tokenModel.generate(prompt, options)) tokens.push(token)
      return tokens
    }
    const answer = await run(text, true)
    await run([...text, ...answer, 1, 2], false) // e.g. a tool result
    const next = [...text, (answer[0] + 1) % vocabSize, 4, 5] // another continuation
    expect(tokenModel.countCached(next)).toBe(length)
    const { numTensors } = tf.memory()
    const continued = await run(next, true)
    expect(tf.memory().numTensors).toBe(numTensors)
    expect(tokenModel.countCached(next)).toBe(next.length) // the checkpoint has moved
    tokenModel.reset()
    expect(tokenModel.countCached(next)).toBe(0)
    expect(await run(next, false)).toEqual(continued)
  })

  it("continues a long text from a kept prompt without leaks (split KV cache)", async () => {
    const tokenModel = new TfjsTokenModel(model)
    const long = Array.from({ length: 1100 }, (_, i) => (i * i + 1) % vocabSize)
    const run = async (prompt: number[], maxTokens: number) => {
      const tokens: number[] = []
      for await (const token of tokenModel.generate(prompt, { maxTokens, keepPrompt: true }))
        tokens.push(token)
      return tokens
    }
    const { numTensors } = tf.memory()
    const answer = await run(long, 3)
    const next = [...long, (answer[0] + 1) % vocabSize, 4, 5]
    expect(tokenModel.countCached(next)).toBe(long.length)
    const continued = await run(next, 3)
    tokenModel.reset()
    expect(await run(next, 3)).toEqual(continued)
    tokenModel.reset()
    // the RoPE table stays: as many tensors as before, but larger
    expect(tf.memory().numTensors - numTensors).toBeLessThanOrEqual(2)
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

describe("TfjsTokenModel with a tap", () => {
  const model = createModel()
  const longModel = createModel(length + 8)
  longModel.setWeights(model.getWeights())
  const hidden = [1, 2, 3].map((i) => model.layers[i].output as tf.SymbolicTensor)

  // copies the rows into JS arrays with the slots of the window, as SceneWriter into GPU buffers
  function createRecorder(numPositions = 16) {
    const window = new TokenWindow(numPositions, true)
    const slots = hidden.map(() => Array<number[] | undefined>(numPositions).fill(undefined))
    let tokens: readonly number[] = []
    const starts: number[] = []
    const onRows = (tapped: { start: number; rows: tf.Tensor[]; tokens: readonly number[] }) => {
      const { start, rows } = tapped
      tokens = tapped.tokens
      starts.push(start)
      const { parts } = window.write(start, rows[0].shape[1]!)
      for (const [i, t] of rows.entries()) {
        const [values] = t.arraySync() as number[][][]
        for (const { slot, offset, count } of parts)
          for (let j = 0; j < count; j++) slots[i][slot + j] = values[offset + j]
      }
    }
    // max. difference to a full forward pass with all tokens
    const getDiff = () =>
      tf.tidy(() => {
        const seen = tokens.slice(0, window.end)
        const padded = [...seen, ...Array<number>(length + 8 - seen.length).fill(0)]
        const input = tf.tensor2d([padded], undefined, "int32")
        const outputs = [1, 2, 3].map((i) => longModel.layers[i].output as tf.SymbolicTensor)
        const expected = tf.model({ inputs: longModel.inputs, outputs }).predict(input)
        let diff = 0
        for (const [i, t] of (expected as tf.Tensor[]).entries()) {
          const [values] = t.arraySync() as number[][][]
          for (let position = window.start; position < window.end; position++)
            for (const [j, v] of slots[i][position % numPositions]!.entries())
              diff = Math.max(diff, Math.abs(v - values[position][j]))
        }
        return diff
      })
    return { tap: { outputs: hidden, onRows, numPositions, chunkSize: 5 }, window, starts, getDiff }
  }

  it("gets the last positions of the full context, the answer stays the same", async () => {
    const expected = await generate(new TfjsTokenModel(model), text, 6)
    const tokenModel = new TfjsTokenModel(model)
    const { tap, window, starts, getDiff } = createRecorder()
    tokenModel.setTap(tap)
    expect(await generate(tokenModel, text, 6)).toEqual(expected)
    expect(starts).toEqual([284, 289, 294, 299, 300, 301, 302, 303, 304])
    expect([window.start, window.end]).toEqual([289, 305])
    expect(getDiff()).toBeLessThan(1e-5)
  })

  it("can start and stop during a generation without leaks", async () => {
    const expected = await generate(new TfjsTokenModel(model), text, 6)
    const tokenModel = new TfjsTokenModel(model)
    const { tap, window, getDiff } = createRecorder()
    await generate(tokenModel, text, 6)
    tokenModel.reset()
    const { numTensors } = tf.memory()
    const tokens: number[] = []
    for await (const token of tokenModel.generate(text, { maxTokens: 6 })) {
      tokens.push(token)
      if (tokens.length === 2) tokenModel.setTap(tap)
      if (tokens.length === 5) tokenModel.setTap(undefined)
    }
    expect(tokens).toEqual(expected)
    expect([window.start, window.end]).toEqual([301, 304])
    expect(getDiff()).toBeLessThan(1e-5)
    tokenModel.reset()
    expect(tf.memory().numTensors).toBe(numTensors)
  })

  it("continues from a kept prompt with the positions that are still there", async () => {
    const tokenModel = new TfjsTokenModel(model)
    const { tap, window, getDiff } = createRecorder()
    tokenModel.setTap(tap)
    const options = { maxTokens: 6, keepPrompt: true }
    let first: number | undefined
    for await (const token of tokenModel.generate(text, options)) first ??= token
    await generate(tokenModel, [...text, (first! + 1) % vocabSize, 4], 1)
    expect([window.start, window.end]).toEqual([289, 302])
    expect(getDiff()).toBeLessThan(1e-5)
  })
})

describe("getTappedChunk", () => {
  it("taps only the last positions, in smaller chunks", () => {
    const tap = { numPositions: 256, chunkSize: 28 }
    const chunks = []
    for (let end = 0; end < 1000;) {
      const chunk = getTappedChunk(end, 1000, tap)
      chunks.push([chunk.end - end, chunk.isTapped])
      end = chunk.end
    }
    expect(chunks.slice(0, 7)).toEqual([
      ...Array.from({ length: 5 }, () => [128, false]),
      [104, false],
      [28, true],
    ])
    expect(chunks.at(-1)).toEqual([4, true])
  })
})

describe("getChunkEnd", () => {
  it("takes smaller chunks for long texts: the scores of 16 heads fit into 128 MiB", () => {
    const numTokens = 32768
    const sizes = new Set<number>()
    for (let start = 0; start < numTokens;) {
      const end = getChunkEnd(start, numTokens)
      expect(end).toBeGreaterThan(start)
      expect(16 * (end - start) * end * 4).toBeLessThanOrEqual(128 * 2 ** 20)
      sizes.add(end - start)
      start = end
    }
    expect([...sizes]).toEqual([128, 64])
    expect(getChunkEnd(100, 130)).toBe(130)
  })
})

describe("pickToken", () => {
  const logits = [1, 2, 1.95, -1]
  const pick = (seen: number[], options = {}) => pickToken(new Float32Array(logits), seen, options)

  it("takes the most likely token, less likely if it was already seen", () => {
    expect(pick([1])).toBe(1)
    expect(pick([1], { repetitionPenalty: 1.1 })).toBe(2)
    expect(pick([1, 2], { repetitionPenalty: 1.1 })).toBe(1)
    const negative = new Float32Array([-1, -1.05]) // also less likely
    expect(pickToken(negative, [0], { repetitionPenalty: 1.1 })).toBe(1)
  })

  it("doesn't change the logits: tfjs returns the same array for the same prompt again", () => {
    const values = new Float32Array(logits)
    pickToken(values, [0, 1, 3], { repetitionPenalty: 1.1 })
    expect(values).toEqual(new Float32Array(logits))
  })

  it("samples only the tokens that are not much less likely than the best one", () => {
    const many = new Float32Array(1000).fill(-100)
    many[700] = 3
    many[300] = 2.5 // before the best one
    many[900] = 3 - 30 * 0.5 - 0.01 // just too unlikely
    const counts = new Map<number, number>()
    for (let i = 0; i < 5000; i++) {
      const token = pickToken(many, [], { temperature: 0.5 })
      counts.set(token, (counts.get(token) ?? 0) + 1)
    }
    expect([...counts.keys()].toSorted()).toEqual([300, 700])
    const expected = 1 / (1 + Math.exp(-0.5 / 0.5)) // of 700
    expect(Math.abs(counts.get(700)! / 5000 - expected)).toBeLessThan(0.03)
  })

  it("samples with the probabilities of the softmax", () => {
    const n = 20000
    const temperature = 0.8
    const counts = [0, 0, 0, 0]
    for (let i = 0; i < n; i++) counts[pick([], { temperature, topP: 1 })]++
    const exp = logits.map((l) => Math.exp(l / temperature))
    const total = exp.reduce((a, b) => a + b)
    for (const [i, count] of counts.entries()) {
      expect(Math.abs(count / n - exp[i] / total)).toBeLessThan(0.015)
    }
  })
})
