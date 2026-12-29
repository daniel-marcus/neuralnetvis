import { describe, expect, it } from "vitest"
import { chunkDocument } from "./chunk"

const getHeadings = (content: string) => chunkDocument("a.md", content).map((c) => c.heading)

describe("chunkDocument", () => {
  it("splits Markdown at headings, with their parents", () => {
    const content =
      "intro\n\n# Setup\n\n## Docker ##\n\n  indented\n\n### Ports\n80\n## Local\nrun\n"
    expect(chunkDocument("a.md", content).map(({ heading, text }) => [heading, text])).toEqual([
      ["", "intro"],
      ["Setup > Docker", "  indented"],
      ["Setup > Docker > Ports", "80"],
      ["Setup > Local", "run"],
    ])
  })

  it("keeps headings without text if no other chunk has them", () => {
    const chunks = chunkDocument("a.md", "# Todo\n## Call Bob\n## Buy milk")
    expect(chunks.map((c) => c.text)).toEqual(["## Call Bob", "## Buy milk"])
  })

  it("removes badges and links from headings", () => {
    const badges = "[![ci][ci-image]][ci-url] ![npm](https://a.b/c.svg)"
    const content = `# Buffer ${badges}\na\n## [Usage](#usage) [1]\nb\n# ![logo](a.png)\nc`
    expect(getHeadings(content)).toEqual(["Buffer", "Buffer > Usage [1]", ""])
  })

  it("ignores headings in code blocks and text files", () => {
    expect(getHeadings("# A\n````sh\n# no\n```\n# no\n````\n# B\nb")).toEqual(["A", "B"])
    expect(chunkDocument("a.txt", "# A\na\n# B\nb")).toEqual([
      { path: "a.txt", heading: "", start: 0, text: "# A\na\n# B\nb" },
    ])
  })

  it("splits long texts at paragraphs, sentences or words, without losing any", () => {
    const paragraph = `${"Some words in a sentence. ".repeat(15).trim()}\n\n`
    const contents = [
      paragraph.repeat(8),
      "Some words in a sentence. ".repeat(100),
      "word ".repeat(500),
      "😀".repeat(1501),
      `x${"😀".repeat(1501)}`,
    ]
    for (const content of contents) {
      const chunks = chunkDocument("a.md", `# A\n${content}`)
      expect(chunks.length).toBeGreaterThan(1)
      for (const { text, start } of chunks) {
        expect(text.length).toBeLessThanOrEqual(1000)
        expect(text.isWellFormed()).toBe(true)
        expect(`# A\n${content}`.slice(start, start + text.length)).toBe(text)
      }
      const joined = chunks.map((c) => c.text).join("")
      expect(joined.replace(/\s/g, "")).toBe(content.replace(/\s/g, ""))
    }
    const [first] = chunkDocument("a.txt", contents[0])
    expect(first.text).toBe(paragraph.repeat(2).trim())
    expect(chunkDocument("a.txt", contents[1])[0].text).toMatch(/\.$/)
  })

  it("has no chunks for empty files", () => {
    expect(chunkDocument("a.md", "")).toEqual([])
    expect(chunkDocument("a.txt", " \n\n")).toEqual([])
  })
})
