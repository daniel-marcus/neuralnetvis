import type { Monty, MontySession, OsCallback } from "@pydantic/monty/wasm"
import type { FileStore } from "@/agent/files"

// Runs Python code of the model with Monty, an interpreter for a subset of Python, in a Web Worker. The code has no
// access to the page, the user's files or the network: there is nothing in the interpreter to reach them. It can only
// use the files that are passed: virtual ones and those of a folder that the user has mounted

const LIMITS = { maxMemory: 64 * 1024 * 1024, maxFeedDurationSecs: 5 }
const MAX_CHARS = 2000 // of the output, the result and errors: the context of the model is small

const importMonty = () => import("@pydantic/monty/wasm")
const importFilesCallback = () => import("./files-callback") // imports Monty, too

let pool: Promise<Monty> | undefined

// loaded with the first call
function getPool() {
  pool ??= importMonty()
    .then(({ Monty }) => Monty.create())
    .catch((e) => {
      pool = undefined // try again with the next call
      throw e
    })
  return pool
}

export interface PythonResult {
  output?: string // printed
  result?: string // of the last expression, as in a notebook
  note?: string
}

interface PythonOptions {
  signal?: AbortSignal
  files?: FileStore // default: no access to files
}

/**
 * Runs the code in a new session: nothing is kept from previous calls, except for files. Throws Python errors with
 * their traceback.
 * When aborted, it returns right away, but the worker is only free again after the code has ended (see LIMITS).
 */
export function runPython(code: string, options: PythonOptions = {}): Promise<PythonResult> {
  const { signal } = options
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(new Error("interrupted"))
    if (signal?.aborted) return onAbort()
    signal?.addEventListener("abort", onAbort, { once: true })
    run(code, options)
      .then(resolve, reject)
      .finally(() => signal?.removeEventListener("abort", onAbort))
  })
}

async function run(code: string, { signal, files }: PythonOptions): Promise<PythonResult> {
  const { MontySyntaxError, MontyError } = await importMonty()
  const filesCallback = files && (await importFilesCallback()).createFilesCallback(files, signal)
  const sandbox = await getPool()
  signal?.throwIfAborted()
  const session = await sandbox.checkout({ limits: LIMITS, osPolicy: { sleep: "zero" } })
  let output = ""
  let hasUsedFiles = false
  const os: OsCallback | undefined =
    filesCallback &&
    ((...call) => {
      hasUsedFiles = true
      return filesCallback(...call)
    })
  const printCallback = (_stream: string, text: string) => {
    if (output.length <= MAX_CHARS) output += text
  }
  try {
    let result: string | undefined
    for (const candidate of [...assignLastExpression(code), code]) {
      output = ""
      try {
        await session.feedRun(candidate, { os, printCallback })
        if (candidate !== code) result = await getResult(session)
        break
      } catch (e) {
        // usually raised before anything runs, but also by the code itself (raise, exec): don't write files twice
        if (!(e instanceof MontySyntaxError) || hasUsedFiles || candidate === code) throw e
      }
    }
    if (!output && result === undefined) {
      return { note: "no output: print the result or end with an expression" }
    }
    return { output: output ? truncate(output) : undefined, result }
  } catch (e) {
    if (!(e instanceof MontyError)) throw e
    const traceback = removePrefix(e.display("traceback" as "type-msg"))
    throw new Error(truncate(output) + truncateStart(traceback), { cause: e })
  } finally {
    void session.close()
  }
}

// Monty returns the value of the last expression, but converted to JS: 1.0 gets 1, instances of classes fail. To get
// its repr() instead, it has to be assigned to a variable. Where it starts is up to the parser: tries all possible
// positions from the end, any wrong one is a syntax error ("pass;" can't be within an expression)
const PREFIX = "pass; _ = ("

function* assignLastExpression(code: string) {
  const starts = [...code.matchAll(/^(?=[^\s#])|;[ \t]*(?=[^\s#])/gm)]
  for (const { index, 0: match } of starts.toReversed()) {
    const start = index + match.length
    yield `${code.slice(0, start)}${PREFIX}${code.slice(start)}\n)`
  }
}

async function getResult(session: MontySession) {
  const result = await session.feedRun("None if _ is None else repr(_)")
  return result === null ? undefined : truncate(String(result))
}

// from the quoted lines, incl. the markers below
const removePrefix = (traceback: string) =>
  traceback.replace(
    /^(.*)pass; _ = \((.*)(\n *[~^]+)?/gm,
    (_, before: string, after: string, markers = "") =>
      before + after + markers.replace(" ".repeat(PREFIX.length), ""),
  )

const truncate = (text: string) =>
  text.length > MAX_CHARS ? `${text.slice(0, MAX_CHARS)}... (truncated)` : text

// the end of a traceback is the error
const truncateStart = (text: string) =>
  text.length > MAX_CHARS ? `(truncated) ...${text.slice(-MAX_CHARS)}` : text
