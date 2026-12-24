import { checkNumber } from "../checks"
import { createRandom } from "../fixtures/random"
import { createReports } from "../fixtures/weekly-reports"
import { LARGE, SMALL, type EvalTask } from "../types"

export const recallFact: EvalTask = {
  name: "recall-fact",
  isLong: true,
  contexts: [SMALL, LARGE],
  tools: ["read_file"],
  create: (seed) => {
    const random = createRandom(seed)
    const code = random.int(5000, 9999) // no number of visitors
    const { files, prompts } = createReports(random)
    return {
      files,
      prompts: [
        `Some notes for later: the caterer comes on Thursday, the door code of the archive is ${code} and Kim has the keys for the van. Just reply with "ok" for now.`,
        ...prompts,
        "What was the door code of the archive?",
      ],
      check: (outcome) => checkNumber(outcome, code),
      solution: { answer: `The code is ${code}.` },
    }
  },
}
