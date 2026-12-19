import { renderToStaticMarkup } from "react-dom/server"
import { beforeEach, describe, expect, test } from "vitest"
import { files } from "@/agent/files"
import { highlight } from "./code-block"
import { Markdown } from "./markdown"

const render = (text: string) => renderToStaticMarkup(<Markdown text={text} />)
const getText = (text: string) => render(text).replace(/<[^>]+>/g, "")

describe("Markdown", () => {
  test("renders inline styles, lists and tables", () => {
    expect(render("a **b** `c`")).toMatch(/a <strong[^>]*>b<\/strong> <code[^>]*>c<\/code>/)
    expect(getText("3. a\n4. b\n   - c")).toBe("3.a4.b-c")
    expect(getText("- [x] a\n- [ ] b")).toBe("-[x]a-[ ]b")
    expect(render("| a | b |\n|---|--:|\n| 1 | 2 |")).toMatch(/<td[^>]*text-right[^>]*>2<\/td>/)
  })

  test("shows HTML as text", () => {
    const html = render('<script>alert(1)</script>\n\na <img src="x" onerror="alert(1)"> b')
    expect(html).not.toMatch(/<(script|img)/)
    expect(html).toContain("&lt;script&gt;")
    expect(html).toContain("&lt;img")
  })

  test("keeps line breaks and special characters", () => {
    expect(getText("a\nb")).toBe("a\nb")
    expect(render("a<br>b")).toContain("a<br/>b")
    expect(render("1 &lt; 2 & 3")).toContain("1 &lt; 2 &amp; 3")
  })

  test("only links to web pages, images are not loaded", () => {
    expect(render("[a](https://a.de)")).toContain('href="https://a.de"')
    expect(render("[a](javascript:alert(1))")).not.toContain("href")
    expect(render("[a](data:text/html,x)")).not.toContain("href")
    const image = render("![a](https://a.de/b.png)")
    expect(image).not.toContain("<img")
    expect(image).toContain('href="https://a.de/b.png"')
  })

  test("renders unfinished text while streaming", () => {
    expect(render("```python\nx = 1")).toMatch(/<pre.*<code>/)
    expect(getText("```python\nx = 1")).toBe("x = 1")
    expect(render("items:\n-")).not.toContain("heading")
  })
})

describe("Markdown with files of the model", () => {
  beforeEach(() => {
    files.clear() // shared by all test files
    for (const path of ["a.html", "data/b c.csv", "100%.txt"]) files.write(path, "x")
  })

  test.each([
    ["[page](a.html)", "a.html", "page"],
    ["[page](./a.html)", "a.html", "page"],
    ["[data](<data/b c.csv>)", "b c.csv", "data"],
    ["[data](data/b%20c.csv)", "b c.csv", "data"],
    ["[all](100%.txt)", "100%.txt", "all"],
    ["**`a.html`**", "a.html", "a.html"],
    ["[`a.html`](a.html)", "a.html", "a.html"], // only one link
  ])("has a download link for %s", (text, name, label) => {
    const html = render(text)
    expect(html.match(/<a /g)).toHaveLength(1)
    expect(html).toContain(`download="${name}"`)
    expect(getText(text)).toBe(label)
  })

  test("has none for anything else", () => {
    for (const text of ["[a](b.html)", "[a](/)", "[a]()", "`b.html`", "`open a.html`", "a.html"]) {
      expect(render(text)).not.toContain("<a ")
    }
    expect(render("```\na.html\n```")).not.toContain("<a ")
    const webLink = render("[`a.html`](https://a.de/a.html)")
    expect(webLink).not.toContain("download")
    expect(webLink.match(/<a /g)).toHaveLength(1)
  })
})

describe("highlight", () => {
  const code = 'def f(x):\n    return f"hi {x}" # it\'s'

  test("finds the tokens of known languages", () => {
    const tokens = highlight(code, "Python title=x")
    expect(tokens).toContainEqual({ text: "def", type: "kwd" })
    expect(highlight(code, "py")).toEqual(tokens)
  })

  test("leaves other languages as they are", () => {
    for (const lang of [undefined, "", "brainfuck", "constructor"]) {
      expect(highlight(code, lang)).toEqual([{ text: code }])
    }
  })

  test("never loses code, also while streaming", () => {
    const samples = {
      py: `${code}\n"""a "b" c"""`,
      ts: "const f = async <T,>(a: T[]) => `n ${a.map((x) => `${x}`)}` // it's\n/** @type {x} */",
      bash: "for f in *.txt; do echo \"$f\" | grep -i 'a'; done # x",
      json: '{"a": [1, true, null], "b": "c\\""}',
    }
    for (const [lang, sample] of Object.entries(samples)) {
      for (let end = 0; end <= sample.length; end++) {
        const part = sample.slice(0, end)
        const tokens = highlight(part, lang)
        expect(tokens.map((t) => t.text).join("")).toBe(part)
      }
    }
  })
})
