import { range, type Random } from "./random"

const NUM_REPORTS = 7
const REPORT_CHARS = 3600 // two reads each

const TEAMS = ["The design team", "The support team", "The warehouse", "Marketing", "The web team"]
const ACTIONS = ["reviewed", "finished", "postponed", "discussed", "started to plan"]
const TOPICS = [
  "the new product photos",
  "the training for new colleagues",
  "the survey among customers",
  "the move to the second floor",
  "the updated price list",
  "the packaging of fragile items",
]
const ADDITIONS = [
  "and will share the details in the next meeting",
  "after a longer discussion about the schedule",
  "although two people were on vacation",
  "with help from an external partner",
]

// the fact is at the end, so that the whole file has to be read
function createReport(random: Random, week: number, visitors: number) {
  let text = `# Report of week ${week}\n\n`
  while (text.length < REPORT_CHARS) {
    text += `${random.pick(TEAMS)} ${random.pick(ACTIONS)} ${random.pick(TOPICS)} ${random.pick(ADDITIONS)}. `
  }
  return `${text}\n\n## Visitors\n\nThe shop had ${visitors} visitors in week ${week}.\n`
}

const getReportPath = (week: number) => `reports/week-${week}.md`

export function createReports(random: Random) {
  const weeks = range(NUM_REPORTS).map((i) => i + 1)
  const visitors = weeks.map(() => random.int(1000, 4999))
  return {
    files: Object.fromEntries(
      weeks.map((week, i) => [getReportPath(week), createReport(random, week, visitors[i])]),
    ),
    prompts: weeks.map(
      (week) =>
        `Read ${getReportPath(week)} up to its end. How many visitors did the shop have? Answer in one sentence.`,
    ),
    lastVisitors: visitors.at(-1)!,
  }
}
