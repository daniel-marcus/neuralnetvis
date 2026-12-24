import { checkFiles } from "../checks"
import { createRandom } from "../fixtures/random"
import { LARGE, type EvalTask } from "../types"

export const editFile: EvalTask = {
  name: "edit-file",
  contexts: [LARGE],
  create: (seed) => {
    const random = createRandom(seed)
    const [oldPort, newPort] = [random.int(3000, 3999), random.int(8000, 8999)]
    const create = (port: number, level: string) =>
      `# Settings of the server\nserver:\n  host: localhost\n  port: ${port} # also in the docs\n  workers: 4\n\nadmin:\n  port: ${oldPort + 1}\n\nlogging:\n  level: ${level}\n  file: server.log\n`
    const path = "config/server.yaml"
    const files = { [path]: create(oldPort, "info"), "README.md": "# Demo\n\nSee config/.\n" }
    const expected = { ...files, [path]: create(newPort, "debug") }
    return {
      files,
      prompts: [
        `Change the port of the server to ${newPort} and the log level to debug in config/server.yaml. Leave everything else as it is.`,
      ],
      check: (outcome) => checkFiles(outcome.files, expected),
      solution: { files: expected },
    }
  },
}
