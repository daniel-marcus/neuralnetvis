import { renderToStaticMarkup } from "react-dom/server"
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest"
import { files } from "@/agent/files"
import { builtInTools } from "@/agent/tools"
import { useGlobalStore } from "@/store"
import { getMenu, runCommand } from "./commands"
import type { ReactNode } from "react"

const getChat = () => useGlobalStore.getState().chat
const { update } = getChat()

const toText = (node: ReactNode) => renderToStaticMarkup(<>{node}</>).replace(/<[^>]+>/g, "")

const navigation = { exit: () => {}, toggleSplit: () => {} }
const run = (input: string) => runCommand(input, navigation)
const getNotice = () => getChat().notice?.map(toText)
const getItems = () => getChat().items.map((i) => (i.type === "turn" ? "turn" : toText(i.content)))
const getValues = (input: string, panel?: string) =>
  getMenu(input, panel)?.options.map((o) => o.value)

beforeEach(() => {
  files.clear() // shared by all test files
  update({ items: [], panel: undefined, notice: undefined, options: {}, toolSwitches: {} })
  update({ modelName: "LFM3-1.7B", isRunning: false })
  update({ isOllamaEnabled: false, ollamaModels: [], ollamaStatus: undefined })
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

describe("/model", () => {
  const mockFetch = (implementation: () => Promise<Response>) => {
    const fetchMock = vi.fn(implementation)
    vi.stubGlobal("fetch", fetchMock)
    return fetchMock
  }
  const listModels = async () =>
    Response.json({ models: [{ name: "qwen3:4b", capabilities: ["completion"] }] })

  afterEach(() => vi.unstubAllGlobals())

  test("only looks for Ollama models after the user has picked it", async () => {
    const fetchMock = mockFetch(listModels)
    run("/model")
    getMenu("", "/model")?.onOpen?.()
    getMenu("/model ")?.onOpen?.()
    expect(fetchMock).not.toHaveBeenCalled()
    expect(getValues("", "/model")?.at(-1)).toBe("ollama")

    update({ panel: undefined }) // as when an option is picked
    run("/model ollama")
    expect(getChat().panel).toBe("/model")
    expect(getMenu("", "/model")?.footer).toContain("looking for")
    await vi.waitFor(() => expect(getValues("", "/model")?.at(-1)).toBe("qwen3:4b"))
    expect(getValues("", "/model")).not.toContain("ollama")
    expect(getMenu("", "/model")?.footer).toBeUndefined()

    getMenu("", "/model")?.onOpen?.()
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  test("can be tried again if Ollama can't be reached", async () => {
    mockFetch(() => Promise.reject(new TypeError("Failed to fetch")))
    run("/model ollama")
    await vi.waitFor(() =>
      expect(getMenu("", "/model")?.footer).toContain("can't connect to Ollama"),
    )
    expect(getChat().isOllamaEnabled).toBe(false)
    expect(getValues("", "/model")).toContain("ollama")
  })

  test("asks Ollama for an unknown name only if it has a tag", async () => {
    const fetchMock = mockFetch(listModels)
    run("/model lfm4")
    expect(getNotice()?.[0]).toBe("no such model: lfm4")
    expect(fetchMock).not.toHaveBeenCalled()
    run("/model nope:1b")
    await vi.waitFor(() => expect(getNotice()?.[0]).toBe("no such model: nope:1b"))
    expect(fetchMock).toHaveBeenCalledOnce()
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
    const names = builtInTools.map((t) => t.name)
    for (const name of names) run(`/tools ${name}`)
    expect(getItems()).toEqual(["tools: bash"]) // the only one that was off
    run("/tools bash")
    expect(getItems()).toEqual(["tools: none"])
    run("/thinking off")
    run(`/tools ${names[0]}`)
    expect(getItems()).toEqual(["thinking: off", `tools: ${names[0]}`])
  })

  test("switches all tools of a group", () => {
    const getMarkers = () =>
      Object.fromEntries(
        getMenu("", "/tools")!.options.map((o) => [o.value, toText(o.marker).trim()]),
      )
    const fileTools = builtInTools.filter((t) => t.group === "files").map((t) => t.name)
    const values = getValues("", "/tools")!
    const start = values.indexOf("files")
    expect(values.slice(start + 1, start + 1 + fileTools.length)).toEqual(fileTools)
    expect(getMarkers()).toMatchObject({ files: "on", write_file: "on" })

    run("/tools write_file")
    expect(getMarkers()).toMatchObject({ files: "some", write_file: "off", read_file: "on" })
    run("/tools files")
    expect(getMarkers()).toMatchObject({ files: "on", write_file: "on" })
    run("/tools files")
    expect(getMarkers()).toMatchObject({ files: "off", run_python: "on", bash: "off" })
    expect(Object.keys(getChat().toolSwitches).toSorted()).toEqual(fileTools.toSorted())
  })
})

describe("completion models", () => {
  test("are only listed if they are not hidden, or the current one", () => {
    expect(getValues("", "/model")).toContain("GPT-2")
    expect(getValues("", "/model")).not.toContain("TinyStories-3M")
    update({ modelName: "TinyStories-3M" })
    expect(getValues("", "/model")).toContain("TinyStories-3M")
  })

  test("have no tools and no system prompt", () => {
    update({ modelName: "GPT-2", systemPrompt: "" })
    for (const command of ["/tools", "/tools bash", "/system abc"]) {
      update({ notice: undefined })
      run(command)
      expect(getNotice()?.[0]).toContain("only continues your text")
    }
    expect(getChat().panel).toBeUndefined()
    expect(getChat().systemPrompt).toBe("")
    expect(getItems()).toEqual([])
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

describe("/split", () => {
  test("opens the scene of the current model, not for Ollama", () => {
    const toggleSplit = vi.fn()
    update({ modelName: "LFM2.5-350M" })
    runCommand("/split", { ...navigation, toggleSplit })
    expect(toggleSplit).toHaveBeenCalledWith(expect.objectContaining({ key: "lfm2.5-350m" }))
    update({ modelName: "qwen3:4b" })
    runCommand("/split", { ...navigation, toggleSplit })
    expect(toggleSplit).toHaveBeenCalledTimes(1)
    expect(getNotice()).toEqual(["only for models in your browser, not for qwen3:4b"])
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
