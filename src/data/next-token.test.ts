import { describe, it, expect, beforeAll } from "vitest"
import { getSeqPosition, sampleNextToken } from "./next-token"
import { tokenizers } from "./tokenizer"

describe("getSeqPosition", () => {
  const tokenizer = new tokenizers.TweetsTokenizer()

  beforeAll(async () => {
    await tokenizer.init()
  })

  it("returns the position of the last word", () => {
    expect(getSeqPosition(tokenizer.encode("i love it", 32), tokenizer)).toBe(3)
  })

  it("returns the <START> position for empty input (prediction of the first word)", () => {
    expect(getSeqPosition(tokenizer.encode("", 32), tokenizer)).toBe(0)
  })

  it("ignores the <END> token of dataset samples", () => {
    const { "<START>": start, "<END>": end, "<PAD>": pad, i, love } = tokenizer.encodeDict
    expect(getSeqPosition([start, i, love, end, pad, pad], tokenizer)).toBe(2)
  })
})

describe("sampleNextToken", () => {
  const probs = [0.1, 0.6, 0.3]

  it("samples proportional to the probabilities", () => {
    // cumulative: [0.1, 0.7, 1.0] with temperature 1
    expect(sampleNextToken(probs, { temperature: 1, random: () => 0.05 })).toBe(0)
    expect(sampleNextToken(probs, { temperature: 1, random: () => 0.5 })).toBe(1)
    expect(sampleNextToken(probs, { temperature: 1, random: () => 0.95 })).toBe(2)
  })

  it("never samples excluded tokens", () => {
    for (const r of [0, 0.3, 0.6, 0.99]) {
      const token = sampleNextToken(probs, { excludedTokens: [1], random: () => r })
      expect(token).not.toBe(1)
    }
  })

  it("prefers likely tokens with low temperature", () => {
    // 0.6^10 / (0.1^10 + 0.6^10 + 0.3^10) > 0.99
    expect(sampleNextToken(probs, { temperature: 0.1, random: () => 0.98 })).toBe(1)
  })

  it("only samples from the nucleus with topP", () => {
    // sorted: 0.6 (token 1), 0.3 (token 2) reach 0.8, token 0 is cut off
    for (const r of [0, 0.3, 0.6, 0.99]) {
      const token = sampleNextToken(probs, { temperature: 1, topP: 0.8, random: () => r })
      expect(token).not.toBe(0)
    }
    // renormalized: [0, 0.67, 0.33]
    expect(sampleNextToken(probs, { temperature: 1, topP: 0.8, random: () => 0.5 })).toBe(1)
    expect(sampleNextToken(probs, { temperature: 1, topP: 0.8, random: () => 0.9 })).toBe(2)
  })

  it("keeps at least the most likely token", () => {
    expect(sampleNextToken(probs, { temperature: 1, topP: 0.01, random: () => 0.99 })).toBe(1)
  })

  it("finds the nucleus in a long tail of small probabilities", () => {
    // token 0: 0.5, tokens 1..n: decreasing, together 0.5. The nucleus (0.9) needs the largest tail tokens
    // that cover 0.4 = 80% of the tail: (1 - k/n)^2 = 0.2, k ≈ 0.553 n
    const n = 10_000
    const tail = Array.from({ length: n }, (_, i) => n - i)
    const tailSum = tail.reduce((a, b) => a + b, 0)
    const longTail = [0.5, ...tail.map((w) => (0.5 * w) / tailSum)]
    const last = sampleNextToken(longTail, { temperature: 1, topP: 0.9, random: () => 0.99999 })
    expect(last).toBeGreaterThan(0.54 * n)
    expect(last).toBeLessThan(0.57 * n)
  })

  it("finds the same nucleus as sorting, also with equal probabilities", () => {
    // few distinct values: many ties at the pivots of the quickselect
    const tiedProbs = Array.from({ length: 5000 }, () => Math.ceil(Math.random() * 20) / 20)
    const topP = 0.7
    // reference: the largest probabilities until topP is reached, all equal to the smallest of them
    const sorted = tiedProbs.toSorted((a, b) => b - a)
    const target = topP * tiedProbs.reduce((a, b) => a + b, 0)
    let [cumulative, threshold] = [0, 0]
    for (const p of sorted) {
      cumulative += p
      threshold = p
      if (cumulative >= target) break
    }
    const nucleus = tiedProbs.flatMap((p, token) => (p >= threshold ? [token] : []))
    for (const r of [0, 0.25, 0.5, 0.75]) {
      const token = sampleNextToken(tiedProbs, { temperature: 1, topP, random: () => r })
      expect(tiedProbs[token]).toBeGreaterThanOrEqual(threshold)
    }
    expect(sampleNextToken(tiedProbs, { temperature: 1, topP, random: () => 0 })).toBe(nucleus[0])
    const last = sampleNextToken(tiedProbs, { temperature: 1, topP, random: () => 1 - 1e-12 })
    expect(last).toBe(nucleus.at(-1))
  })
})
