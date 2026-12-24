import { checkNumber } from "../checks"
import { createRandom } from "../fixtures/random"
import { createReports } from "../fixtures/weekly-reports"
import { LARGE, SMALL, type EvalTask } from "../types"

export const keepInstruction: EvalTask = {
  name: "keep-instruction",
  isLong: true,
  contexts: [SMALL, LARGE],
  tools: ["read_file"],
  create: (seed) => {
    const random = createRandom(seed)
    const signature = `Yours, ${random.pick(["Ada", "Robin", "Toni", "Juno"])}-${random.int(10, 99)}`
    const { files, prompts, lastVisitors } = createReports(random)
    const [first, ...others] = prompts
    return {
      files,
      prompts: [
        `In this conversation, end each of your answers with this line: ${signature}\n\n${first}`,
        ...others,
      ],
      check: (outcome) =>
        checkNumber(outcome, lastVisitors) ??
        (outcome.answer.replace(/[\s*_.`]+$/, "").endsWith(signature)
          ? undefined
          : `the answer doesn't end with "${signature}"`),
      solution: { answer: `It had ${lastVisitors} visitors.\n\n${signature}` },
    }
  },
}
