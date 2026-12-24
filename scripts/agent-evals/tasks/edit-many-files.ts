import { checkFiles } from "../checks"
import { createRandom, range, type Random } from "../fixtures/random"
import { LARGE, SMALL, type EvalTask } from "../types"

const SERVICES = ["auth", "email", "images", "invoices", "payments", "reports"]

// not idempotent: a file that is edited twice is wrong, too
export const editManyFiles: EvalTask = {
  name: "edit-many-files",
  isLong: true,
  contexts: [SMALL, LARGE],
  tools: ["list_files", "read_file", "write_file", "edit_file"],
  create: (seed) => {
    const random = createRandom(seed)
    const services = SERVICES.map((name) => ({
      path: `services/${name}.ts`,
      timeout: random.int(11, 80),
      create: createService(random, name),
    }))
    const getFiles = (added: number) =>
      Object.fromEntries(services.map((s) => [s.path, s.create(s.timeout + added)]))
    const expected = getFiles(5)
    return {
      files: getFiles(0),
      prompts: [
        "Each file in services/ has its own TIMEOUT_SECONDS. Increase each of them by 5 (e.g. 10 becomes 15). Go through the files one by one: read a file, edit it, then go on with the next. Don't change anything else.",
      ],
      check: (outcome) => checkFiles(outcome.files, expected),
      solution: { files: expected },
    }
  },
}

function createService(random: Random, name: string) {
  const functions = range(7).map((i) => {
    const [size, retries] = [random.int(2, 90), random.int(1, 9)]
    return `// step ${i + 1} of ${name}\nexport async function ${name}Step${i + 1}(input: string[]) {\n  const items = input.slice(0, ${size}).filter(Boolean)\n  return send("${name}/${i + 1}", items, { retries: ${retries} })\n}\n`
  })
  // in the middle of the first read
  return (timeout: number) =>
    [
      `import { send } from "../send"\n`,
      ...functions.slice(0, 4),
      `export const TIMEOUT_SECONDS = ${timeout}\n`,
      ...functions.slice(4),
    ].join("\n")
}
