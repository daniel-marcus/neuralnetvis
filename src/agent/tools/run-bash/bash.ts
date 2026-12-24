import { decodeText } from "../../text"
import type { FileStore } from "../../files"
import type { CommandName, InMemoryFs } from "just-bash/browser"

// Runs commands of the model with just-bash, a simulated shell in TypeScript: no processes and no network. It only
// gets a copy of the files, changes are written back after the command

const ROOT = "/home/user" // everything else (e.g. /tmp) is gone after the command
const MAX_CHARS = 2000 // of the output: the context of the model is small
const MAX_ERROR_CHARS = 500
const MAX_PROBLEMS = 3
const UNAVAILABLE = ["gzip", "gunzip", "zcat"] // they need Node
const MAX_TIME_MS = 30_000 // incl. reading the files of a folder

// loaded with the first call
const importBash = () => import("just-bash/browser")

/** Nothing is kept from previous calls, except for files. When aborted, the files stay as they are. */
export async function runBash(command: string, files: FileStore, signal?: AbortSignal) {
  const { Bash, InMemoryFs, getCommandNames } = await importBash()
  signal?.throwIfAborted()
  const fs = new InMemoryFs()
  const copy = copyFiles(files, fs)
  const bash = new Bash({
    fs,
    cwd: ROOT,
    env: { HOME: ROOT },
    commands: (getCommandNames() as CommandName[]).filter((name) => !UNAVAILABLE.includes(name)),
    executionLimitProfile: "hardened",
    executionLimits: { maxExecutionTimeMs: MAX_TIME_MS },
    sleep: async () => {},
  })
  // on the same line, for the line numbers of errors. Raw: keeps the indentation of heredocs
  const script = `shopt -s globstar; ${command}`
  const { stdout, stderr, exitCode } = await bash.exec(script, { signal, rawScript: true })
  if (signal?.aborted) throw new Error("interrupted")
  const problems = await copy.writeBack()

  const parts = [
    truncate(stdout, MAX_CHARS, ", use head, sed -n or a narrower search"),
    truncate(stderr, MAX_ERROR_CHARS),
    ...problems.slice(0, MAX_PROBLEMS).map((problem) => `(${problem})`),
    problems.length > MAX_PROBLEMS && `(${problems.length - MAX_PROBLEMS} more problems)`,
    exitCode !== 0 && `(exit code ${exitCode})`,
  ].filter(Boolean)
  return parts.length ? parts.join("\n") : "(no output)"
}

// Files are only read when a command needs them: a folder can have thousands
function copyFiles(files: FileStore, fs: InMemoryFs) {
  const paths = files.paths()
  const originals = new Map<string, string>() // that were read
  const problems: string[] = []
  let isDone = false
  let unread: string | undefined

  fs.mkdirSync(ROOT, { recursive: true })
  for (const path of paths) {
    fs.writeFileLazy(`${ROOT}/${path}`, async () => {
      if (isDone) {
        unread = path
        return ""
      }
      try {
        const content = await files.read(path)
        originals.set(path, content)
        return content
      } catch (e) {
        // the shell only tells that there is no such file
        problems.push(`can't read ${path}: ${getErrorMessage(e)}`)
        throw e
      }
    })
  }

  async function writeBack() {
    isDone = true // from now on, reading only tells which files no command has read or replaced
    const newPaths = new Set<string>()
    for (const fullPath of fs.getAllPaths()) {
      if (!fullPath.startsWith(`${ROOT}/`) || !(await fs.lstat(fullPath)).isFile) continue
      const path = fullPath.slice(ROOT.length + 1)
      newPaths.add(path)
      try {
        const content = decodeText(await fs.readFileBuffer(fullPath))
        if (content === undefined) throw new Error("not a text file")
        if (unread !== path && content !== originals.get(path)) files.write(path, content)
      } catch (e) {
        problems.push(`${path} not saved: ${getErrorMessage(e)}`)
      }
      unread = undefined
    }
    for (const path of paths) {
      if (newPaths.has(path)) continue
      try {
        files.delete(path)
      } catch (e) {
        problems.push(getErrorMessage(e))
      }
    }
    return problems
  }

  return { writeBack }
}

function truncate(text: string, maxChars: number, hint = "") {
  const trimmed = text.trimEnd()
  if (trimmed.length <= maxChars) return trimmed
  return `${trimmed.slice(0, maxChars)}... (truncated, ${trimmed.length} characters in total${hint})`
}

const getErrorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e))
