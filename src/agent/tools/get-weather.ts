import type { BuiltInTool } from "./types"

const CONDITIONS = ["sunny", "cloudy", "rain", "snow"]

export const getWeather: BuiltInTool = {
  name: "get_weather",
  description: "Get the current weather for a city",
  note: "fake data",
  parameters: {
    type: "object",
    properties: {
      city: { type: "string", description: "Name of the city" },
      unit: {
        type: "string",
        enum: ["celsius", "fahrenheit"],
        description: "Temperature unit, default: celsius",
      },
    },
    required: ["city"],
  },
  run: ({ city, unit = "celsius" }) => {
    if (!city) throw new Error("city is missing")
    if (unit !== "celsius" && unit !== "fahrenheit") throw new Error(`unknown unit: ${unit}`)
    // always the same for a city
    let hash = 0
    for (const char of String(city).toLowerCase()) hash = (hash * 31 + char.codePointAt(0)!) % 9973
    const condition = CONDITIONS[hash % CONDITIONS.length]
    const celsius = condition === "snow" ? -(hash % 8) : 5 + (hash % 25)
    const temperature = unit === "celsius" ? celsius : Math.round(celsius * 1.8 + 32)
    return { city, condition, temperature, unit }
  },
}
