import { afterEach, expect, it, vi } from "vitest"
import { getWeather } from "./get-weather"

const BERLIN = { name: "Berlin", country: "Germany", latitude: 52.5, longitude: 13.4 }

afterEach(() => vi.unstubAllGlobals())

function stubApi({ places = [BERLIN], temperature = 5.6, code = 3 } = {}) {
  const urls: URL[] = []
  vi.stubGlobal("fetch", async (input: string) => {
    const url = new URL(input)
    urls.push(url)
    if (url.host.startsWith("geocoding")) {
      return Response.json(places.length ? { results: places } : {})
    }
    return Response.json({ current: { temperature_2m: temperature, weather_code: code } })
  })
  return urls
}

it("gets the weather at the coordinates of the city", async () => {
  const urls = stubApi()
  expect(await getWeather.run({ city: "berlin" })).toEqual({
    city: "Berlin",
    country: "Germany",
    condition: "cloudy",
    temperature: 6,
    unit: "celsius",
  })
  expect(urls[0].searchParams.get("name")).toBe("berlin")
  const { latitude, longitude, temperature_unit } = Object.fromEntries(urls[1].searchParams)
  expect([latitude, longitude, temperature_unit]).toEqual(["52.5", "13.4", "celsius"])
})

it("gets the temperature in fahrenheit", async () => {
  const urls = stubApi({ temperature: 42.3 })
  const result = await getWeather.run({ city: "Berlin", unit: "fahrenheit" })
  expect(result).toMatchObject({ temperature: 42, unit: "fahrenheit" })
  expect(urls[1].searchParams.get("temperature_unit")).toBe("fahrenheit")
})

it.each([
  [0, "clear"],
  [2, "partly cloudy"],
  [48, "fog"],
  [55, "drizzle"],
  [63, "rain"],
  [81, "rain"],
  [75, "snow"],
  [86, "snow"],
  [95, "thunderstorm"],
  [42, "unknown"],
])("describes the weather code %i as %s", async (code, condition) => {
  stubApi({ code })
  expect(await getWeather.run({ city: "Berlin" })).toMatchObject({ condition })
})

it("throws for wrong arguments and unknown cities", async () => {
  const urls = stubApi({ places: [] })
  await expect(getWeather.run({})).rejects.toThrow("city is missing")
  await expect(getWeather.run({ city: "Berlin", unit: "kelvin" })).rejects.toThrow("unknown unit")
  expect(urls).toHaveLength(0)
  await expect(getWeather.run({ city: "Xqzzy" })).rejects.toThrow("unknown city: Xqzzy")
})
