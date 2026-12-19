import { describe, expect, it } from "vitest"
import { createDiff } from "./diff"

const SIGNS = { context: " ", add: "+", remove: "-" }
const format = (before: string, after: string) =>
  createDiff(before, after).map((hunk) =>
    hunk.map(({ type, number, text }) => `${number}${SIGNS[type]}${text}`),
  )

const numbers = Array.from({ length: 20 }, (_, i) => `l${i + 1}`)

describe("createDiff", () => {
  it("shows whole lines with their numbers and the lines around them", () => {
    const after = numbers.join("\n").replace("l10\n", "x10\ny\n")
    const lines = ["7 l7", "8 l8", "9 l9", "10-l10", "10+x10", "11+y", "12 l11", "13 l12", "14 l13"]
    expect(format(numbers.join("\n"), after)).toEqual([lines])
  })

  it("separates changes that are far from each other", () => {
    const after = numbers.filter((l) => l !== "l2" && l !== "l19").join("\n")
    expect(format(numbers.join("\n"), after)).toEqual([
      ["1 l1", "2-l2", "2 l3", "3 l4", "4 l5"],
      ["15 l16", "16 l17", "17 l18", "19-l19", "18 l20"],
    ])
  })

  it("ignores a missing line break at the end", () => {
    expect(format("a", "a\nb")).toEqual([["1 a", "2+b"]])
    expect(format("a", "a\n")).toEqual([])
  })

  it("shows a file that is empty afterwards", () => {
    expect(format("a\nb", "")).toEqual([["1-a", "2-b"]])
  })
})
