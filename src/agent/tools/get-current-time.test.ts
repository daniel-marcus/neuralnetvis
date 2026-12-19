import { expect, it, vi } from "vitest"
import { getCurrentTime } from "./get-current-time"

it("uses the time zone", () => {
  vi.useFakeTimers({ now: new Date("2026-12-31T23:30:00Z") })
  expect(getCurrentTime.run({ timezone: "Europe/Berlin" })).toEqual({
    date: "2027-01-01",
    time: "00:30",
    weekday: "Friday",
    timezone: "Europe/Berlin",
  })
  vi.useRealTimers()
  expect(() => getCurrentTime.run({ timezone: "Berlin" })).toThrow()
})
