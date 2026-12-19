import type { BuiltInTool } from "./types"

export const getCurrentTime: BuiltInTool = {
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
