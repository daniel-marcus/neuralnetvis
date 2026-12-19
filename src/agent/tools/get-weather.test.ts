import { expect, it } from "vitest"
import { getWeather } from "./get-weather"

it("is the same for a city, in both units", () => {
  const celsius = getWeather.run({ city: "Berlin" }) as { temperature: number }
  expect(getWeather.run({ city: "Berlin" })).toEqual(celsius)
  expect(getWeather.run({ city: "Berlin", unit: "fahrenheit" })).toMatchObject({
    temperature: Math.round(celsius.temperature * 1.8 + 32),
  })
  expect(() => getWeather.run({})).toThrow("city is missing")
})
