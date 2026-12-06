import type { TokenizerType } from "./tokenizer"

// Next token prediction: the model predicts the next token for every position of the input sequence.
// The visualization shows the prediction at the "current" position = the last (typed) word.

export function getSeqPosition(tokens: ArrayLike<number>, tokenizer?: TokenizerType) {
  const { "<PAD>": pad, "<END>": end } = tokenizer?.encodeDict ?? {}
  let position = 0
  for (let i = 0; i < tokens.length; i++) {
    if (tokens[i] !== pad && tokens[i] !== end) position = i
  }
  return position
}

// sample the next token from the predicted probabilities, as generate() in ml-notebooks/tweets.py
// temperature < 1: more conservative (likely words), > 1: more random
// topP < 1: only sample from the most likely tokens that together cover topP of the probability (nucleus)
// Runs for every generated token over the whole vocabulary (LFM2.5: 65536): a typed array and plain loops
// instead of array methods (6 → <1ms per token)
export function sampleNextToken(
  probs: ArrayLike<number>,
  { temperature = 0.8, topP = 1, excludedTokens = [] as number[], random = Math.random } = {},
) {
  const weights = new Float64Array(probs.length)
  const exponent = 1 / temperature
  for (let token = 0; token < probs.length; token++) weights[token] = probs[token] ** exponent
  for (const token of excludedTokens) weights[token] = 0
  if (topP < 1) keepNucleus(weights, topP)
  let threshold = random() * sum(weights)
  for (let token = 0; token < weights.length; token++) {
    threshold -= weights[token]
    if (threshold < 0) return token
  }
  return weights.findLastIndex((w) => w > 0) // rounding errors
}

// zeroes the weights outside the nucleus: the most likely tokens are kept until they reach topP of the total
function keepNucleus(weights: Float64Array, topP: number) {
  const threshold = getNucleusThreshold(weights, topP * sum(weights))
  for (let token = 0; token < weights.length; token++) {
    if (weights[token] < threshold) weights[token] = 0
  }
}

// the smallest weight in the nucleus without sorting (GPT-2: 50257 tokens, the nucleus can be thousands):
// partitions around a random pivot and continues with the side that contains the threshold (weighted quickselect),
// in place in a copy of the weights
function getNucleusThreshold(weights: Float64Array, target: number) {
  if (target <= 0) return 0
  const values = weights.slice()
  let [start, end] = [0, values.length] // the range that contains the threshold
  for (;;) {
    const pivot = values[start + Math.floor(Math.random() * (end - start))]
    // [start, upperEnd): larger than the pivot, [upperEnd, i): equal, [lowerStart, end): smaller
    let [upperEnd, i, lowerStart, upperSum, pivotSum] = [start, start, end, 0, 0]
    while (i < lowerStart) {
      const value = values[i]
      if (value > pivot) {
        values[i++] = values[upperEnd]
        values[upperEnd++] = value
        upperSum += value
      } else if (value < pivot) {
        values[i] = values[--lowerStart]
        values[lowerStart] = value
      } else {
        pivotSum += value
        i++
      }
    }
    if (upperSum >= target) end = upperEnd // the threshold is larger than the pivot
    else if (upperSum + pivotSum >= target || lowerStart === end) return pivot // (no smaller: rounding errors)
    else {
      target -= upperSum + pivotSum // still needed from the smaller weights
      start = lowerStart
    }
  }
}

function sum(values: Float64Array) {
  let total = 0
  for (let i = 0; i < values.length; i++) total += values[i]
  return total
}
