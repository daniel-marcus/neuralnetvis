import { renderToStaticMarkup } from "react-dom/server"
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest"
import { files } from "@/agent/files"
import { useGlobalStore } from "@/store"
import { getMenu, runCommand } from "./commands"
import type { ReactNode } from "react"

const getChat = () => useGlobalStore.getState().chat
const { update } = getChat()

const toText = (node: ReactNode) => renderToStaticMarkup(<>{node}</>).replace(/<[^>]+>/g, "")

const run = (input: string) => runCommand(input, () => {})
const getNotice = () => getChat().notice?.map(toText)
const getItems = () => getChat().items.map((i) => (i.type === "turn" ? "turn" : toText(i.content)))
const getValues = (input: string, panel?: string) =>
  getMenu(input, panel)?.options.map((o) => o.value)

beforeEach(() => {
  files.clear() // shared by all test files
  update({ items: [], panel: undefined, notice: undefined, options: {}, toolSwitches: {} })
  update({ modelName: "LFM3-1.7B", ollamaModels: [], isRunning: false })
})

describe("getMenu", () => {
  test("completes the commands", () => {
    expect(getValues("/t")).toEqual(["/tools", "/thinking", "/trace"])
    expect(getValues("/nope")).toBeUndefined()
    expect(getValues("hello /t")).toBeUndefined()
  })

  test("completes the args, but not after them", () => {
    expect(getValues("/thinking ")).toEqual(["on", "off"])
    expect(getValues("/set temp")).toEqual(["temperature"])
    expect(getValues("/set temperature ")).toBeUndefined()
    expect(getValues("/system abc")).toBeUndefined()
  })

  test("filters the options of a panel, also without any matches", () => {
    expect(getValues("LFM3", "/model")).toEqual(["LFM3-1.7B"])
    expect(getValues("nope", "/model")).toEqual([])
  })

  test("preselects the current option or an exact match", () => {
    expect(getMenu("", "/model")?.defaultIdx).toBe(1)
    const ollamaModels = ["qwen3.5:4b", "qwen3:latest"].map((name) => ({ name, isRemote: false }))
    update({ ollamaModels })
    const menu = getMenu("/model qwen3")!
    expect(menu.options[menu.defaultIdx].value).toBe("qwen3:latest")
  })
})

describe("runCommand", () => {
  test("opens the panel without touching the conversation", () => {
    run("/model")
    expect(getChat().panel).toBe("/model")
    expect(getItems()).toEqual([])
  })

  test("shows errors as a notice", () => {
    run("/nope")
    expect(getNotice()?.[0]).toBe("unknown command: /nope")
    expect(getItems()).toEqual([])
  })

  test("/clear waits for the answer", () => {
    getChat().print("abc")
    update({ isRunning: true })
    run("/clear")
    expect(getItems()).toEqual(["abc"])
    update({ isRunning: false })
    run("/clear")
    expect(getItems()).toEqual([])
  })
})

describe("/files", () => {
  test("lists the files with their sizes and the total", () => {
    files.write("a.txt", "ä") // 2 bytes
    files.write("data/b.csv", "x".repeat(1234))
    const menu = getMenu("", "/files")!
    expect(menu.options.map((o) => [toText(o.marker), o.value])).toEqual([
      ["   2 B", "a.txt"],
      ["1.2 KB", "data/b.csv"],
    ])
    expect(toText(menu.footer)).toBe("1.2 KB in 2 files · download all")
  })

  test("has no summary for a single file and no panel without files", () => {
    run("/files")
    expect(getChat().panel).toBeUndefined()
    expect(getNotice()).toEqual(["no files yet: drop some here or let the model write them"])
    files.write("a.txt", "")
    expect(getMenu("", "/files")?.footer).toBeUndefined()
  })

  test("prints a file to the conversation", async () => {
    files.write("a.txt", "abc")
    run("/files a.txt")
    await vi.waitFor(() => expect(getItems()).toEqual(["", "a.txt", "abc"]))
  })
})

describe("/tools", () => {
  test("leaves a single note for several changes", () => {
    const names = getValues("", "/tools")!
    for (const name of names) run(`/tools ${name}`)
    expect(getItems()).toEqual(["tools: bash"]) // the only one that was off
    run("/tools bash")
    expect(getItems()).toEqual(["tools: none"])
    run("/thinking off")
    run(`/tools ${names[0]}`)
    expect(getItems()).toEqual(["thinking: off", `tools: ${names[0]}`])
  })
})

describe("/set", () => {
  test("asks for the value and changes it", () => {
    expect(run("/set temperature")).toBe("/set temperature ")
    expect(getNotice()).toEqual(["temperature has to be a number from 0 to 2"])
    expect(run("/set temperature 0.5")).toBeUndefined()
    expect(getChat().options).toEqual({ temperature: 0.5 })
    expect(getItems()).toEqual(["temperature: 0.5"])
  })
})

describe("/thinking", () => {
  const getCurrent = () => getMenu("", "/thinking")?.options.find((o) => o.isCurrent)?.value

  test("changes the setting, keeps the others", () => {
    update({ options: { temperature: 1 } })
    expect(getCurrent()).toBe("on")
    run("/thinking off")
    expect(getCurrent()).toBe("off")
    expect(getChat().options).toEqual({ temperature: 1, thinking: false })
  })

  test("rejects other values", () => {
    run("/thinking maybe")
    expect(getNotice()).toEqual(["thinking has to be on or off"])
    expect(getChat().options).toEqual({})
  })

  test("tells that it has no effect on LFM2.5", () => {
    update({ modelName: "LFM2.5-350M" })
    run("/thinking off")
    expect(getNotice()).toEqual(["no effect on LFM2.5-350M, it never thinks"])
  })
})

describe("/mount", () => {
  afterEach(() => vi.unstubAllGlobals())

  const createHandle = () => ({
    kind: "directory",
    name: "repo",
    async *entries() {
      yield ["a.txt", { kind: "file", getFile: async () => new File(["abc"], "a.txt") }]
    },
  })

  test("mounts the picked folder read-only until /mount none or /clear", async () => {
    const showDirectoryPicker = vi.fn(async () => createHandle())
    vi.stubGlobal("window", { showDirectoryPicker })
    run("/mount")
    await vi.waitFor(() => expect(getChat().folderName).toBe("repo"))
    expect(showDirectoryPicker).toHaveBeenCalledWith({ mode: "read" })
    expect(getItems()).toEqual(["folder: repo (1 text files, read-only)"])
    expect(await files.read("a.txt")).toBe("abc")

    run("/mount none")
    expect(files.has("a.txt")).toBe(false)
    expect(getChat().folderName).toBeUndefined()

    run("/mount")
    await vi.waitFor(() => expect(files.has("a.txt")).toBe(true))
    run("/clear")
    expect(files.has("a.txt")).toBe(false)
    expect(getChat().folderName).toBeUndefined()
  })

  test("needs a browser with the API", () => {
    vi.stubGlobal("window", {})
    run("/mount")
    expect(getNotice()?.[0]).toContain("try Chrome or Edge")
  })
})
