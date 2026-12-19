import { evaluateExpression } from "./evaluate-expression"
import type { Tool } from "./types"

export interface BuiltInTool extends Tool {
  note?: string // for the user, not for the model
}

const calculate: BuiltInTool = {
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

const getCurrentTime: BuiltInTool = {
  name: "get_current_time",
  description: "Get the current date and time",
  parameters: {
    type: "object",
    properties: {
      timezone: {
        type: "string",
        description: "IANA time zone, e.g. Europe/Berlin, default: the user's time zone",
      },
    },
    required: [],
  },
  run: ({ timezone }) => {
    const timeZone = timezone ? String(timezone) : undefined // unknown: RangeError
    const format = new Intl.DateTimeFormat("en-CA", {
      timeZone,
      weekday: "long",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      hourCycle: "h23",
    })
    const parts = Object.fromEntries(format.formatToParts(new Date()).map((p) => [p.type, p.value]))
    return {
      date: `${parts.year}-${parts.month}-${parts.day}`,
      time: `${parts.hour}:${parts.minute}`,
      weekday: parts.weekday,
      timezone: format.resolvedOptions().timeZone,
    }
  },
}

const CONDITIONS = ["sunny", "cloudy", "rain", "snow"]

const getWeather: BuiltInTool = {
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

export const builtInTools: BuiltInTool[] = [calculate, getCurrentTime, getWeather]
