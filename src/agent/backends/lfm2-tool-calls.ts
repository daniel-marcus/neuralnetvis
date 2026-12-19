import type { ToolCall } from "../types"

// LFM2.5 writes tool calls as a Python list of function calls with keyword arguments:
// <|tool_call_start|>[get_weather(city='Berlin', unit="celsius"), ...]<|tool_call_end|>

const CALL_BLOCK = /<\|tool_call_start\|>(.*?)(?:<\|tool_call_end\|>|$)/gs

export function parseToolCalls(text: string): { calls: ToolCall[]; error?: string } {
  const calls: ToolCall[] = []
  for (const [, block] of text.matchAll(CALL_BLOCK)) {
    try {
      calls.push(...new CallParser(block).parse())
    } catch (e) {
      return { calls, error: `malformed tool call: ${block} (${(e as Error).message})` }
    }
  }
  return { calls }
}

const CONSTANTS = new Map<string, unknown>([
  ["True", true],
  ["true", true],
  ["False", false],
  ["false", false],
  ["None", null],
  ["null", null],
])

const ESCAPES: Record<string, string> = { n: "\n", r: "\r", t: "\t" }

// recursive descent, only literals as values
class CallParser {
  private pos = 0

  constructor(private text: string) {}

  parse() {
    const calls = this.peek("[")
      ? this.parseList("[", "]", () => this.parseCall())
      : [this.parseCall()]
    this.skipSpaces()
    if (this.pos < this.text.length) throw this.error()
    return calls
  }

  private parseCall(): ToolCall {
    const name = this.match(/[A-Za-z_][\w.]*/y)
    if (!name) throw this.error()
    const args = this.parseList("(", ")", () => {
      const key = this.match(/[A-Za-z_]\w*/y)
      if (!key) throw this.error()
      this.expect("=")
      return [key, this.parseValue()] as const
    })
    return { name, args: Object.fromEntries(args) }
  }

  private parseValue(): unknown {
    if (this.peek("[")) return this.parseList("[", "]", () => this.parseValue())
    if (this.peek("{")) {
      const entries = this.parseList("{", "}", () => {
        const key = this.parseString()
        this.expect(":")
        return [key, this.parseValue()] as const
      })
      return Object.fromEntries(entries)
    }
    if (this.peek("'") || this.peek('"')) return this.parseString()
    const number = this.match(/[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/y)
    if (number) return Number(number)
    const word = this.match(/[A-Za-z]+/y)
    if (word && CONSTANTS.has(word)) return CONSTANTS.get(word)
    throw this.error()
  }

  private parseString() {
    this.skipSpaces()
    const quote = this.text[this.pos]
    if (quote !== "'" && quote !== '"') throw this.error()
    const isTriple = this.text.startsWith(quote.repeat(3), this.pos)
    const end = isTriple ? quote.repeat(3) : quote
    let value = ""
    for (this.pos += end.length; this.pos < this.text.length; this.pos++) {
      const char = this.text[this.pos]
      if (this.text.startsWith(end, this.pos)) {
        this.pos += end.length
        return value
      }
      if (char === "\\") {
        const next = this.text[++this.pos] ?? ""
        value += ESCAPES[next] ?? (/[\\'"]/.test(next) ? next : `\\${next}`)
      } else value += char
    }
    throw new Error("unterminated string")
  }

  // comma-separated items, a trailing comma is allowed
  private parseList<T>(open: string, close: string, parseItem: () => T) {
    this.expect(open)
    const items: T[] = []
    while (!this.peek(close)) {
      items.push(parseItem())
      if (!this.peek(",")) break
      this.expect(",")
    }
    this.expect(close)
    return items
  }

  private skipSpaces() {
    while (/\s/.test(this.text[this.pos] ?? "")) this.pos++
  }

  private peek(char: string) {
    this.skipSpaces()
    return this.text[this.pos] === char
  }

  private expect(char: string) {
    if (!this.peek(char)) throw this.error(char)
    this.pos++
  }

  private match(regex: RegExp) {
    this.skipSpaces()
    regex.lastIndex = this.pos
    const match = regex.exec(this.text)?.[0]
    if (match) this.pos += match.length
    return match
  }

  private error(expected?: string) {
    const found = this.text[this.pos] ?? "end"
    return new Error(
      `${expected ? `expected ${expected}, ` : ""}unexpected ${found} at position ${this.pos}`,
    )
  }
}
