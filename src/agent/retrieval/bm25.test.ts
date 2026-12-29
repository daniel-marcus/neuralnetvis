import { describe, expect, it } from "vitest"
import { rankChunks } from "./bm25"

function rank(query: string, texts: string[], heading = "") {
  const chunks = texts.map((text) => ({ path: "a.txt", heading, start: 0, text }))
  const { ranked, missingWords } = rankChunks(query, chunks)
  return { order: ranked.map((r) => r.index), missingWords }
}

describe("rankChunks", () => {
  it("prefers rare words", () => {
    const texts = ["server log", "server port", "server name", "docker log"]
    expect(rank("server docker", texts).order[0]).toBe(3)
  })

  it("prefers repeated words and short chunks", () => {
    expect(rank("port", ["port a b c", "port port b c", "x"]).order).toEqual([1, 0])
    expect(rank("port", [`port ${"a ".repeat(50)}`, "port a", "x"]).order).toEqual([1, 0])
  })

  it("finds longer words, exact ones first", () => {
    const texts = ["die Kündigungsfrist", "die KÜNDIGUNG", "die Miete"]
    expect(rank("Kündigung", texts).order).toEqual([1, 0])
    expect(rank("Kündigung".normalize("NFD"), texts).order).toEqual([1, 0])
    expect(rank("Kündigungsfristen", texts)).toEqual({
      order: [],
      missingWords: ["kündigungsfristen"],
    })
    expect(rank("por", ["port"]).order).toEqual([]) // too short
  })

  it("also searches headings and paths", () => {
    expect(rank("docker", ["x"], "Setup > Docker").order).toEqual([0])
    expect(rank("a.txt", ["x"]).order).toEqual([0])
  })

  it("ignores stop words, unless there are no others", () => {
    expect(rank("what is the port", ["what is the", "port"])).toEqual({
      order: [1],
      missingWords: [],
    })
    expect(rank("who", ["who", "x"]).order).toEqual([0])
  })

  it("works without chunks or words", () => {
    expect(rank("foo", [])).toEqual({ order: [], missingWords: ["foo"] })
    expect(rank("?!", ["foo"])).toEqual({ order: [], missingWords: [] })
  })
})
