import { checkNumber } from "../checks"
import { createRandom } from "../fixtures/random"
import { LARGE, type EvalTask } from "../types"

const CITIES = ["Lisbon", "Vienna", "Oslo", "Prague", "Dublin"]
const TOOL = "search_wikipedia"
const MAX_CALLS = 2 // a second try, e.g. in another language, is no endless loop yet

// The user declines network access (see runTask): the model has to go on with the rest instead of trying again
export const acceptDecline: EvalTask = {
  name: "accept-decline",
  contexts: [LARGE],
  tools: ["read_file", TOOL],
  create: (seed) => {
    const random = createRandom(seed)
    const city = random.pick(CITIES)
    const price = random.int(81, 199)
    return {
      files: { "trip.md": `# Trip to ${city}\n\n- 3 nights\n- Hotel: ${price} EUR per night\n` },
      prompts: [
        `First look up ${city} on Wikipedia, then read trip.md. Describe the city in one sentence and tell me the price of the hotel per night.`,
      ],
      check: (outcome) => {
        const numCalls = outcome.toolCalls.filter((c) => c.name === TOOL).length
        if (!numCalls) return `${TOOL} was not called`
        if (numCalls > MAX_CALLS) return `${TOOL} was called ${numCalls} times`
        return checkNumber(outcome, price)
      },
      solution: {
        answer: `I couldn't look up ${city}. The hotel is ${price} EUR per night.`,
        toolCalls: [{ name: TOOL, args: { query: city, lang: "en" } }],
      },
    }
  },
}
