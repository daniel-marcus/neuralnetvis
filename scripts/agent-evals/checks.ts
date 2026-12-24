import type { Outcome } from "./types"

// also finds 12345 in "12,345"
const hasNumber = (text: string, value: number) =>
  new RegExp(`(?<!\\d)${value}(?!\\d)`).test(text.replace(/(\d),(?=\d{3})/g, "$1"))

export const checkNumber = ({ answer }: Outcome, value: number) =>
  hasNumber(answer, value) ? undefined : `${value} is not in the answer`

// no other changes, but new files are allowed. Ignores whitespace at the end
export function checkFiles(actual: Record<string, string>, expected: Record<string, string>) {
  const wrong = Object.keys(expected).filter(
    (path) => actual[path]?.trimEnd() !== expected[path].trimEnd(),
  )
  return wrong.length ? `wrong content: ${wrong.join(", ")}` : undefined
}
