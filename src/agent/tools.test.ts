import { describe, expect, it, vi } from "vitest"
import { evaluateExpression } from "./evaluate-expression"
import { builtInTools } from "./tools"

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

const run = (name: string, args: Record<string, unknown> = {}) =>
  builtInTools.find((t) => t.name === name)!.run(args)

describe("builtInTools", () => {
  it("get_current_time should use the time zone", () => {
    vi.useFakeTimers({ now: new Date("2026-12-31T23:30:00Z") })
    expect(run("get_current_time", { timezone: "Europe/Berlin" })).toEqual({
      date: "2027-01-01",
      time: "00:30",
      weekday: "Friday",
      timezone: "Europe/Berlin",
    })
    vi.useRealTimers()
    expect(() => run("get_current_time", { timezone: "Berlin" })).toThrow()
  })

  it("get_weather should be the same for a city, in both units", () => {
    const celsius = run("get_weather", { city: "Berlin" }) as { temperature: number }
    expect(run("get_weather", { city: "Berlin" })).toEqual(celsius)
    expect(run("get_weather", { city: "Berlin", unit: "fahrenheit" })).toMatchObject({
      temperature: Math.round(celsius.temperature * 1.8 + 32),
    })
    expect(() => run("get_weather")).toThrow("city is missing")
  })
})
