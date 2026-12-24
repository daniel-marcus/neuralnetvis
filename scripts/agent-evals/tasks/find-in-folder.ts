import { checkNumber } from "../checks"
import { createRandom, type Random } from "../fixtures/random"
import { LARGE, type EvalTask } from "../types"

const AREAS = ["cart", "orders", "users", "search", "billing"]
const PARTS = ["api", "format", "helpers", "state", "types", "validate"]

export const findInFolder: EvalTask = {
  name: "find-in-folder",
  contexts: [LARGE],
  create: (seed) => {
    const random = createRandom(seed)
    const paths = AREAS.flatMap((area) => PARTS.map((part) => `src/${area}/${part}.ts`))
    const files = Object.fromEntries(paths.map((path) => [path, createModule(random, path)]))
    const limit = random.int(31, 99)
    const target = random.pick(paths)
    const user = random.pick(paths.filter((path) => path !== target))
    files[target] += `\nexport const FREE_SHIPPING_LIMIT = ${limit} // EUR\n`
    const source = target.replace("src/", "@/").replace(".ts", "")
    files[user] =
      `import { FREE_SHIPPING_LIMIT } from "${source}"\n\n${files[user]}\nexport const hasFreeShipping = (total: number) => total >= FREE_SHIPPING_LIMIT\n`
    return {
      files,
      prompts: [
        "From which order value is shipping free in this codebase? Tell me the value and the path of the file that defines it.",
      ],
      check: (outcome) =>
        checkNumber(outcome, limit) ??
        (outcome.answer.includes(target) ? undefined : `${target} is not in the answer`),
      solution: { answer: `${limit} EUR, see ${target}` },
    }
  },
}

function createModule(random: Random, path: string) {
  const [, area, part] = path.replace(".ts", "").split("/")
  return `// ${part} of ${area}\nexport const ${area.toUpperCase()}_PAGE_SIZE = ${random.int(10, 30)}\n\nexport function ${part}${area[0].toUpperCase()}${area.slice(1)}(items: string[]) {\n  return items.slice(0, ${random.int(2, 9)})\n}\n`
}
