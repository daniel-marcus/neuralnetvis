import { describe, it, expect } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { MultiHeadAttention } from "./layers/multi-head-attention"
import { RMSNormalization } from "./layers/rms-normalization"
import { ZeroPadding1D } from "./layers/zero-padding1d"
import { DepthwiseConv1D } from "./layers/depthwise-conv1d"
import { RotaryGroupQueryAttention } from "./layers/rotary-group-query-attention"
import { IncrementalActivations } from "./incremental-activations"

const [vocabSize, seqLen, dim] = [11, 8, 8]

// two pre-LN decoder blocks: embedding -> (LN -> attention -> add -> dense -> add) x 2
function createDecoder() {
  const inp = tf.input({ shape: [seqLen], dtype: "int32" })
  let x = tf.layers
    .embedding({ inputDim: vocabSize, outputDim: dim })
    .apply(inp) as tf.SymbolicTensor
  for (let i = 0; i < 2; i++) {
    const h = tf.layers.layerNormalization().apply(x) as tf.SymbolicTensor
    const mha = MultiHeadAttention.constructorFunc({ numHeads: 2, keyDim: 4 })
    x = tf.layers
      .add()
      .apply([
        x,
        mha.apply([h, h], { useCausalMask: true }) as tf.SymbolicTensor,
      ]) as tf.SymbolicTensor
    const ff = tf.layers.dense({ units: dim, activation: "relu" }).apply(x) as tf.SymbolicTensor
    x = tf.layers.add().apply([x, ff]) as tf.SymbolicTensor
  }
  const logits = tf.layers.dense({ units: vocabSize }).apply(x) as tf.SymbolicTensor
  const out = tf.layers.activation({ activation: "softmax" }).apply(logits) as tf.SymbolicTensor
  return tf.model({ inputs: inp, outputs: out })
}

// LFM2: a short convolution block (C * conv(B * x), causal) and an attention block (RoPE, GQA, qk-norm), each
// with a SwiGLU MLP, see ml-notebooks/lfm2.py
const apply = (layer: tf.layers.Layer, x: tf.SymbolicTensor | tf.SymbolicTensor[]) =>
  layer.apply(x) as tf.SymbolicTensor

function createLfm2(length = seqLen) {
  const inp = tf.input({ shape: [length], dtype: "int32" })
  let x = apply(tf.layers.embedding({ inputDim: vocabSize, outputDim: dim }), inp)
  for (const block of ["conv", "attention"]) {
    let h = apply(RMSNormalization.constructorFunc({ epsilon: 1e-5 }), x)
    if (block === "conv") {
      const [b, c, v] = [0, 1, 2].map(() =>
        apply(tf.layers.dense({ units: dim, useBias: false }), h),
      )
      const padded = apply(
        ZeroPadding1D.constructorFunc({ padding: [2, 0] }),
        apply(tf.layers.multiply(), [b, v]),
      )
      const conv = apply(DepthwiseConv1D.constructorFunc({ kernelSize: 3, useBias: false }), padded)
      h = apply(
        tf.layers.dense({ units: dim, useBias: false }),
        apply(tf.layers.multiply(), [c, conv]),
      )
    } else {
      const attention = RotaryGroupQueryAttention.constructorFunc({
        headDim: 2,
        numQueryHeads: 4,
        numKeyValueHeads: 2,
        qkNormEpsilon: 1e-5,
      })
      h = attention.apply([h, h], { useCausalMask: true }) as tf.SymbolicTensor
    }
    x = apply(tf.layers.add(), [x, h])
    h = apply(RMSNormalization.constructorFunc({ epsilon: 1e-5 }), x)
    const gate = apply(tf.layers.dense({ units: 2 * dim, activation: "swish", useBias: false }), h)
    const up = apply(tf.layers.dense({ units: 2 * dim, useBias: false }), h)
    x = apply(tf.layers.add(), [
      x,
      apply(
        tf.layers.dense({ units: dim, useBias: false }),
        apply(tf.layers.multiply(), [gate, up]),
      ),
    ])
  }
  const logits = apply(tf.layers.dense({ units: vocabSize }), x)
  const out = apply(tf.layers.activation({ activation: "softmax" }), logits)
  return tf.model({ inputs: inp, outputs: out })
}

const tokens = [3, 1, 4, 1, 5, 9, 2, 6]
const pad = (text: number[]) => [...text, ...Array(seqLen - text.length).fill(0)]
const maxDiff = (a: tf.Tensor, b: tf.Tensor) => tf.tidy(() => a.sub(b).abs().max().dataSync()[0])

describe.each([
  ["GPT-2", createDecoder],
  ["LFM2", () => createLfm2()],
])("IncrementalActivations (%s)", (_, create) => {
  const model = create()
  // incl. the input layer, without the padding layers (invisible, longer sequence)
  const outputs = model.layers
    .filter((l) => l.getClassName() !== "ZeroPadding1D")
    .map((l) => l.output as tf.SymbolicTensor)
  const reference = tf.model({ inputs: model.inputs, outputs })

  // full forward pass vs. incremental: same activations at the text's positions, zeros after it
  function expectSameAsFullPass(activations: tf.Tensor[], text: number[]) {
    const expected = reference.predict(
      tf.tensor2d([pad(text)], [1, seqLen], "int32"),
    ) as tf.Tensor[]
    const n = text.length
    for (const [i, t] of activations.entries()) {
      const isModelOutput = i === outputs.length - 1 // only the last position
      const exp = isModelOutput ? expected[i].slice([0, n - 1], [1, 1]) : expected[i]
      expect(t.shape).toEqual(exp.shape)
      if (isModelOutput) expect(maxDiff(t, exp)).toBeLessThan(1e-5)
      else {
        expect(maxDiff(t.slice([0, 0], [1, n]), exp.slice([0, 0], [1, n]))).toBeLessThan(1e-5)
        expect(tf.tidy(() => t.slice([0, n]).abs().max().dataSync()[0])).toBe(0) // padding
      }
    }
    tf.dispose(expected)
  }

  it("matches a full forward pass while the text grows and after an edit", () => {
    const incremental = new IncrementalActivations(model, outputs)
    // prompt, one token, two tokens (causal mask with an offset), one token, edited text
    const texts = [3, 4, 6, 7].map((n) => tokens.slice(0, n)).concat([[7, 7, 7, 7, 7]])
    for (const text of texts) {
      const activations = incremental.update(text, outputs)!
      expectSameAsFullPass(activations, text)
      tf.dispose(activations)
    }
    incremental.dispose()
    expect(incremental.update(tokens, outputs)).toBeUndefined()
  })

  it("advance returns only the new rows and keeps only the model output", () => {
    const full = new IncrementalActivations(model, outputs)
    const incremental = new IncrementalActivations(model, outputs, { keepRows: false })
    // grows by 3, 1 and 2 tokens, the same text, edited text, shorter text
    const texts = [3, 4, 6, 6]
      .map((n) => tokens.slice(0, n))
      .concat([
        [7, 7, 7, 7],
        [7, 7],
      ])
    const starts = texts.map((text) => {
      const { start, rows, output } = incremental.advance(text)!
      const expected = full.update(text, outputs)!
      const numNew = text.length - start
      expect(rows.length).toBe(numNew ? outputs.length - 1 : 0)
      for (const [i, t] of rows.entries()) {
        const exp = expected[i].slice([0, start], [1, numNew])
        expect(t.shape).toEqual(exp.shape)
        expect(maxDiff(t, exp)).toBeLessThan(1e-5)
      }
      expect(maxDiff(output, expected.at(-1)!)).toBeLessThan(1e-5)
      tf.dispose([rows, output, expected])
      return start
    })
    expect(starts).toEqual([0, 3, 4, 6, 0, 0])
    expect(() => incremental.update(tokens, outputs)).toThrow()
    full.dispose()
    incremental.dispose()
    expect(incremental.advance(tokens)).toBeUndefined()
  })

  it("keeps only the rows, the keys and values and the convolution inputs of the current text", () => {
    const incremental = new IncrementalActivations(model, outputs)
    tf.dispose(incremental.update(tokens.slice(0, 2), outputs))
    const numTensors = tf.memory().numTensors
    tf.dispose(incremental.update(tokens.slice(0, 3), outputs))
    tf.dispose(incremental.update([5, 5], outputs)) // edited: starts over
    expect(tf.memory().numTensors).toBe(numTensors)
    incremental.dispose()
  })
})

describe("IncrementalActivations beyond the input length of the model", () => {
  // no position embeddings: the weights don't depend on the length
  const length = 3 * seqLen
  const [model, longModel] = [createLfm2(), createLfm2(length)]
  longModel.setWeights(model.getWeights())
  const text = Array.from({ length }, (_, i) => (i * i + 3) % vocabSize)

  it.each([
    ["token by token", 1],
    ["in chunks", 5],
    ["at once", length],
  ])("gives the probabilities of a longer model (%s)", (_, chunk) => {
    const incremental = new IncrementalActivations(model, model.outputs)
    const expected = longModel.predict(tf.tensor2d([text], [1, length], "int32")) as tf.Tensor
    for (let n = chunk; n < length + chunk; n += chunk) {
      const end = Math.min(n, length)
      const [probs] = incremental.update(text.slice(0, end), model.outputs)!
      expect(probs.shape).toEqual([1, 1, vocabSize])
      expect(maxDiff(probs, expected.slice([0, end - 1], [1, 1]))).toBeLessThan(1e-5)
    }
    incremental.dispose()
  })
})
