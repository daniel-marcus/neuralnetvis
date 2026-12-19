import type { BuiltInTool } from "./types"

export const calculate: BuiltInTool = {
  name: "calculate",
  description: "Evaluate an arithmetic expression",
  parameters: {
    type: "object",
    properties: {
      expression: {
        type: "string",
        description: "Expression with numbers, + - * / and parentheses, e.g. (2 + 3) * 4",
      },
    },
    required: ["expression"],
  },
  run: ({ expression }) => ({ result: evaluateExpression(String(expression ?? "")) }),
}

// Arithmetic without eval: + - * / % ^ (or **) and parentheses
export function evaluateExpression(expression: string): number {
  const tokens = expression.match(/\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+|\*\*|[-+*/%^()]|\S/g) ?? []
  let pos = 0

  function parseSum(): number {
    let value = parseProduct()
    while (tokens[pos] === "+" || tokens[pos] === "-") {
      value = tokens[pos++] === "+" ? value + parseProduct() : value - parseProduct()
    }
    return value
  }

  function parseProduct(): number {
    let value = parseSigned()
    for (;;) {
      const operator = tokens[pos]
      if (operator !== "*" && operator !== "/" && operator !== "%") return value
      pos++
      const right = parseSigned()
      if (operator !== "*" && right === 0) throw new Error("division by zero")
      value = operator === "*" ? value * right : operator === "/" ? value / right : value % right
    }
  }

  function parseSigned(): number {
    if (tokens[pos] === "-") {
      pos++
      return -parseSigned()
    }
    if (tokens[pos] === "+") pos++
    return parsePower()
  }

  // right-associative, binds stronger than the sign before it: -2 ** 2 = -4
  function parsePower(): number {
    const base = parseAtom()
    if (tokens[pos] !== "^" && tokens[pos] !== "**") return base
    pos++
    return base ** parseSigned()
  }

  function parseAtom(): number {
    const token = tokens[pos++]
    if (token === "(") {
      const value = parseSum()
      if (tokens[pos++] !== ")") throw new Error("missing )")
      return value
    }
    if (token === undefined || !/^[\d.]/.test(token) || Number.isNaN(Number(token))) {
      throw new Error(`unexpected ${token ?? "end"} in expression`)
    }
    return Number(token)
  }

  const result = parseSum()
  if (pos < tokens.length) throw new Error(`unexpected ${tokens[pos]} in expression`)
  return Number(result.toPrecision(15)) // 0.1 + 0.2 = 0.3
}
