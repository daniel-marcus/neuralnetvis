import { describe, expect, it } from "vitest"
import { runPython } from "./python"

// with the real interpreter, in worker threads instead of Web Workers

describe("runPython", () => {
  it.each([
    ["print('a; b')\n2 ** 100", { output: "a; b\n", result: "1267650600228229401496703205376" }],
    ["1.0", { result: "1.0" }],
    ["x = 5; x  # y; z", { result: "5" }],
    ["max(\n  1,\n  2,\n)", { result: "2" }],
    ["'''a\nb'''.upper()", { result: "'A\\nB'" }],
    ["from collections import Counter\nCounter('aab')", { result: "Counter({'a': 2, 'b': 1})" }],
    ["import math\nprint(math.sqrt(16))", { output: "4.0\n" }],
  ])("returns the output and the last expression of %j", async (code, expected) => {
    expect(await runPython(code)).toEqual(expected)
  })

  it.each(["x = 5", "for i in [1]:\n  i", "# nothing", ""])("has a note for %j", async (code) => {
    expect(await runPython(code)).toEqual({ note: expect.stringContaining("no output") })
  })

  it("throws errors with the original code in the traceback", async () => {
    const error = await runPython("def f(x):\n  return 1 / x\nprint('a')\nf(0)").catch((e) => e)
    expect(error.message).toMatch(/^a\nTraceback/)
    expect(error.message).toContain("line 4, in <module>\n    f(0)\n    ~~~~\n")
    expect(error.message).toMatch(/ZeroDivisionError: division by zero$/)
    await expect(runPython("x = (")).rejects.toThrow("SyntaxError")
  })

  it.each([
    ["import js", "ModuleNotFoundError"],
    ["open('/etc/hosts').read()", "PermissionError"],
    ["import os\nos.environ['HOME']", "not supported"],
    ["import socket", "ModuleNotFoundError"],
  ])("has no access to the host: %j", async (code, error) => {
    await expect(runPython(code)).rejects.toThrow(error)
  })

  it("keeps nothing from previous calls", async () => {
    await runPython("secret = 1")
    await expect(runPython("secret")).rejects.toThrow("NameError")
  })

  it("limits the memory and the output", async () => {
    await expect(runPython("x = [0] * 10 ** 9")).rejects.toThrow("MemoryError")
    const { output, result } = await runPython("print('x' * 10000)\n'y' * 10000")
    expect(output).toMatch(/^x{2000}\.\.\. \(truncated\)$/)
    expect(result).toMatch(/^'y{1999}\.\.\. \(truncated\)$/)
  })

  it("doesn't wait for sleep", async () => {
    expect(await runPython("import time\ntime.sleep(60)\n1")).toEqual({ result: "1" })
  })

  it("stops waiting when aborted, the code after the time limit", { timeout: 10_000 }, async () => {
    const loop = "while True: pass"
    const controller = new AbortController()
    const start = performance.now()
    const [timedOut, aborted, other] = await Promise.all([
      runPython(loop).catch((e) => e.message),
      runPython(loop, controller.signal).catch(
        (e) => `${e.message} ${performance.now() - start < 2000}`,
      ),
      runPython("1 + 1"), // meanwhile
      new Promise((resolve) => setTimeout(resolve, 300)).then(() => controller.abort()),
    ])
    expect(timedOut).toMatch("time limit exceeded")
    expect(aborted).toBe("interrupted true")
    expect(other).toEqual({ result: "2" })
    await expect(runPython("1", AbortSignal.abort())).rejects.toThrow("interrupted")
  })
})
