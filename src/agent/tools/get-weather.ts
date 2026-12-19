import { fetchJson } from "./fetch-json"
import type { BuiltInTool } from "./types"

// https://open-meteo.com/en/docs

const GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
const FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

interface Places {
  results?: { name: string; country?: string; latitude: number; longitude: number }[]
}

interface Forecast {
  current: { temperature_2m: number; weather_code: number }
}

export const getWeather: BuiltInTool = {
  name: "get_weather",
  description: "Get the current weather for a city",
  note: "from open-meteo.com",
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
  run: async ({ city, unit = "celsius" }, signal) => {
    if (!city) throw new Error("city is missing")
    if (unit !== "celsius" && unit !== "fahrenheit") throw new Error(`unknown unit: ${unit}`)
    const query = { name: String(city), count: 1, language: "en" }
    const { results } = await fetchJson<Places>(GEOCODING_URL, query, signal)
    const place = results?.[0]
    if (!place) throw new Error(`unknown city: ${city}`)
    const { current } = await fetchJson<Forecast>(
      FORECAST_URL,
      {
        latitude: place.latitude,
        longitude: place.longitude,
        current: "temperature_2m,weather_code",
        temperature_unit: unit,
      },
      signal,
    )
    return {
      city: place.name,
      country: place.country, // there are many cities with the same name
      condition: getCondition(current.weather_code),
      temperature: Math.round(current.temperature_2m),
      unit,
    }
  },
}

// WMO weather codes, without the intensities
function getCondition(code: number) {
  if (code <= 1) return "clear"
  if (code === 2) return "partly cloudy"
  if (code === 3) return "cloudy"
  if (code === 45 || code === 48) return "fog"
  if (code >= 51 && code <= 57) return "drizzle"
  if ((code >= 61 && code <= 67) || (code >= 80 && code <= 82)) return "rain"
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return "snow"
  if (code >= 95 && code <= 99) return "thunderstorm"
  return "unknown"
}
