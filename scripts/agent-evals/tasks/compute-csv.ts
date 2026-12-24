import { checkNumber } from "../checks"
import { createRandom, range } from "../fixtures/random"
import { LARGE, type EvalTask } from "../types"

export const computeCsv: EvalTask = {
  name: "compute-csv",
  contexts: [LARGE],
  create: (seed) => {
    const random = createRandom(seed)
    const regions = ["north", "south", "east", "west"]
    const rows = range(200).map((i) => ({
      id: i + 1,
      region: random.pick(regions),
      amount: random.int(10, 999),
    }))
    const region = random.pick(regions)
    const total = rows.reduce((sum, r) => (r.region === region ? sum + r.amount : sum), 0)
    const lines = rows.map((r) => `${r.id},${r.region},${r.amount}`)
    return {
      files: { "sales.csv": ["id,region,amount", ...lines].join("\n") },
      prompts: [`What is the total amount of the region ${region} in @sales.csv?`],
      check: (outcome) => checkNumber(outcome, total),
      solution: { answer: `It is ${total.toLocaleString("en-US")}.` },
    }
  },
}
