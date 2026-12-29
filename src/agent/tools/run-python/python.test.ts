import { describe, expect, it, vi } from "vitest"
import { FileStore } from "@/agent/files"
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
      runPython(loop, { signal: controller.signal }).catch(
        (e) => `${e.message} ${performance.now() - start < 2000}`,
      ),
      runPython("1 + 1"), // meanwhile
      new Promise((resolve) => setTimeout(resolve, 300)).then(() => controller.abort()),
    ])
    expect(timedOut).toMatch("time limit exceeded")
    expect(aborted).toBe("interrupted true")
    expect(other).toEqual({ result: "2" })
    await expect(runPython("1", { signal: AbortSignal.abort() })).rejects.toThrow("interrupted")
  })
})

function createFiles(contents: Record<string, string> = {}) {
  const files = new FileStore()
  for (const [path, content] of Object.entries(contents)) files.write(path, content)
  return files
}

describe("runPython with files", () => {
  it("reads, writes and appends with open", async () => {
    const files = createFiles({ "a.txt": "1\n2\n" })
    const code = `
with open('a.txt') as f:
  total = sum(int(line) for line in f)
with open('out/b.txt', 'w') as f:
  f.write(str(total))
  f.write('!')
with open('out/b.txt', 'a') as f:
  f.write('?')
open('a.txt', 'w').close()
open('new.txt', 'a').close()
open('/out/b.txt').read()`
    expect(await runPython(code, { files })).toEqual({ result: "'3!?'" })
    expect(await files.read("out/b.txt")).toBe("3!?")
    expect(await files.read("a.txt")).toBe("")
    expect(await files.read("new.txt")).toBe("")
  })

  it("supports pathlib and os", async () => {
    const files = createFiles({ "data/a.csv": "a", "data/sub/b.csv": "b", "c.txt": "c" })
    const code = `
import os
from pathlib import Path
Path('empty').mkdir()
print(os.listdir(), sorted(p.name for p in Path('data').iterdir()))
print(Path('data').exists(), Path('data').is_dir(), Path('data').is_file(), os.path.isfile('c.txt'))
print(os.path.exists('/'), os.path.exists('x'), Path('../c.txt').read_text())
Path('c.txt').unlink()
Path('c.txt').unlink(missing_ok=True)
Path('d.txt').write_text('ä😀')`
    expect(await runPython(code, { files })).toEqual({
      output: "['c.txt', 'data'] ['a.csv', 'sub']\nTrue True False True\nTrue False c\n",
      result: "2",
    })
    expect(files.list().map((f) => f.path)).toEqual(["d.txt", "data/a.csv", "data/sub/b.csv"])
  })

  it("keeps files for the next call, incl. csv, json and modules", async () => {
    const files = createFiles()
    const code = `
import csv, json
with open('a.csv', 'w', newline='') as f:
  csv.writer(f).writerows([['x', 1], ['y', 2]])
with open('a.json', 'w') as f:
  json.dump({'a': 1}, f)
with open('helper.py', 'w') as f:
  f.write('def double(x): return 2 * x')`
    await runPython(code, { files })
    const next = `
import csv, json
from helper import double
with open('a.csv') as f:
  rows = list(csv.reader(f))
with open('a.json') as f:
  print(rows, json.load(f), double(2))`
    expect(await runPython(next, { files })).toEqual({
      output: "[['x', '1'], ['y', '2']] {'a': 1} 4\n",
    })
  })

  it.each(["open('/etc/hosts')", "Path('x').read_text()", "Path('x').unlink()", "os.listdir('x')"])(
    "has only the given files: %s",
    async (expression) => {
      const code = `import os\nfrom pathlib import Path\n${expression}`
      const files = createFiles()
      await expect(runPython(code, { files })).rejects.toThrow("FileNotFoundError: no such file")
      const caught = `
import os
from pathlib import Path
try:
  ${expression}
except FileNotFoundError as e:
  print('caught')`
      expect(await runPython(caught, { files })).toEqual({ output: "caught\n" })
    },
  )

  it.each([
    ["import js", "ModuleNotFoundError"],
    ["import os\nos.environ['HOME']", "not supported"],
    ["open('a.txt', 'wb')", "PermissionError"],
    ["from pathlib import Path\nlist(Path('.').glob('*'))", "use os.listdir"],
    ["open('a.txt', 'a').write('x' * 1_000_000)", "file too large"],
  ])("throws for %j, without changes", async (code, error) => {
    const files = createFiles({ "a.txt": "a" })
    await expect(runPython(code, { files })).rejects.toThrow(error)
    expect(await files.read("a.txt")).toBe("a")
  })

  it.each(["raise SyntaxError('a')", "exec('x = (')"])("writes only once: %s", async (code) => {
    const files = createFiles()
    const promise = runPython(`open('a.txt', 'a').write('a')\n${code}`, { files })
    await expect(promise).rejects.toThrow("SyntaxError")
    expect(await files.read("a.txt")).toBe("a")
  })

  it("can't change files after an abort", { timeout: 10_000 }, async () => {
    const files = createFiles()
    const controller = new AbortController()
    const { signal } = controller
    const code = `
while True:
  try:
    open('a.txt', 'w').write('a')
  except RuntimeError:
    pass`
    const promise = runPython(code, { signal, files }).catch((e) => e.message)
    await vi.waitFor(() => expect(files.has("a.txt")).toBe(true), 5000)
    controller.abort()
    expect(await promise).toBe("interrupted")
    files.clear()
    await new Promise((resolve) => setTimeout(resolve, 300))
    expect(files.list()).toEqual([])
  })
})
