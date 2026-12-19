import { memo } from "react"
import { tokenizeWith, type ShjLanguageData, type ShjToken } from "@speed-highlight/core/tokenize"
import bash from "@speed-highlight/core/languages/bash.js"
import js from "@speed-highlight/core/languages/js.js"
import json from "@speed-highlight/core/languages/json.js"
import py from "@speed-highlight/core/languages/py.js"
import ts from "@speed-highlight/core/languages/ts.js"

const LANGUAGES: Record<string, ShjLanguageData> = { bash, js, json, py, ts }

const ALIASES: Record<string, string> = {
  javascript: "js",
  jsx: "js",
  mjs: "js",
  jsonc: "json",
  python: "py",
  python3: "py",
  sh: "bash",
  shell: "bash",
  zsh: "bash",
  tsx: "ts",
  typescript: "ts",
}

// all other types have the color of the text
const TOKEN_COLORS: Partial<Record<ShjToken, string>> = {
  kwd: "text-[#e0568c]", // lighter accent
  str: "text-[#b5d67a]", // softer marker
  num: "text-[#d9a066]",
  bool: "text-[#d9a066]",
  func: "text-[#7fb4e0]",
  class: "text-[#b79be8]",
  type: "text-[#b79be8]",
  var: "text-[#8fc7c0]",
  cmnt: "text-[#716c78]", // lighter muted
}

interface CodeToken {
  text: string
  type?: ShjToken
}

// "lang" as written after the opening fence, e.g. "python" or "js title=x"
export function highlight(code: string, lang = ""): CodeToken[] {
  const name = lang.trim().split(/\s/)[0].toLowerCase()
  const key = ALIASES[name] ?? name
  const plain = [{ text: code }]
  if (!Object.hasOwn(LANGUAGES, key)) return plain
  const tokens: CodeToken[] = []
  try {
    const onToken = (text: string, type?: ShjToken) => void tokens.push({ text, type })
    tokenizeWith(code, LANGUAGES[key], onToken, { languages: LANGUAGES })
  } catch {
    return plain
  }
  // never lose code for the sake of colors
  return tokens.map((t) => t.text).join("") === code ? tokens : plain
}

interface CodeBlockProps {
  code: string
  lang?: string
}

export const CodeBlock = memo(function CodeBlock({ code, lang }: CodeBlockProps) {
  return (
    <pre className="pl-[1ch] border-l border-menu-border overflow-x-auto text-white/80">
      <code>
        {highlight(code, lang).map(({ text, type }, i) => {
          const color = type && TOKEN_COLORS[type]
          return color ? (
            <span key={i} className={color}>
              {text}
            </span>
          ) : (
            text
          )
        })}
      </code>
    </pre>
  )
})
