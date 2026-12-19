import { describe, expect, it } from "vitest"
import { evaluateExpression } from "./calculate"

describe("evaluateExpression", () => {
  it.each([
    ["1234 * 5678", 7006652],
    ["100 - 7 * 12.50", 12.5],
    ["(2 + 3) * -4", -20],
    ["2 ** 3 ^ 2", 512],
    ["-2 ** 2", -4],
    ["10 / 4 / 5 % 2", 0.5],
    ["0.1 + 0.2", 0.3],
    ["1.5e3 + .5", 1500.5],
  ])("%s = %d", (expression, result) => expect(evaluateExpression(expression)).toBe(result))

  it.each(["", "1 +", "(1", "1 2", "alert(1)", "1 / 0", "1.2.3", "x * 2"])(
    "throws for %s",
    (expression) => expect(() => evaluateExpression(expression)).toThrow(),
  )
})
