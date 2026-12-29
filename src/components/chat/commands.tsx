import { listOllamaModels } from "@/agent/backends/ollama"
import { files } from "@/agent/files"
import { scanFolder } from "@/agent/folder"
import { resetPermissions } from "@/agent/permissions"
import { builtInTools, toolGroups } from "@/agent/tools"
import { useGlobalStore } from "@/store"
import { getErrorMessage } from "@/utils/error"
import { formatBytes } from "@/utils/helpers"
import {
  BROWSER_MODELS,
  canThink,
  getBrowserModel,
  getChatOptions,
  isCompletionModel,
  type BrowserModel,
} from "@/store/chat"
import { getActiveTools, isToolActive } from "./active-tools"
import { DownloadAllLink, DownloadLink } from "./download-link"
import { enableOllama, resetSession, selectModel } from "./session"
import type { ReactNode } from "react"
import type { BuiltInTool } from "@/agent/tools/types"
import type { SelectOption } from "../tui"

const getChat = () => useGlobalStore.getState().chat

export const Hint = ({ children }: { children: ReactNode }) => (
  <span className="text-muted">{children}</span>
)

export interface Navigation {
  exit: () => void // to the terminal
  toggleSplit: (model: BrowserModel) => void // the current one
}

interface Command {
  usage: string
  description: string
  // returns the next input line, if any. The arg is only empty if there are no options
  run: (arg: string, navigation: Navigation) => string | void
  getOptions?: () => SelectOption[] // args to choose from, shown at the prompt
  onOpen?: () => void // when the options are shown, e.g. to update them
  getFooter?: () => ReactNode // below the options
  emptyNotice?: string // without any options
  staysOpen?: boolean // to pick several options
}

const BUSY_NOTICE = "wait for the answer or stop it with Esc first"

const getCompletionNotice = (modelName: string) =>
  `not for ${modelName}, it only continues your text`

const LOOK_FOR_OLLAMA = "ollama" // option of /model

const SETTINGS = {
  temperature: { key: "temperature", min: 0, max: 2, hint: "0: always the most likely token" },
  top_p: { key: "topP", min: 0.01, max: 1, hint: "only used with a temperature > 0" },
  repetition_penalty: { key: "repetitionPenalty", min: 1, max: 2, hint: "1: off" },
  max_tokens: { key: "maxTokens", min: 1, max: 8192, hint: "per answer" },
} as const

const commands: Record<string, Command> = {
  "/model": {
    usage: "/model [name]",
    description: "switch to another model, also of a local Ollama server",
    getOptions: () => {
      const { modelName, isOllamaEnabled, ollamaModels } = getChat()
      const models = [
        ...BROWSER_MODELS.filter((m) => !m.isHidden || m.name === modelName).map(
          ({ name, downloadSize, isCompletion }) => ({
            name,
            note: `in your browser (${downloadSize})${isCompletion ? ", only continues texts" : ""}`,
          }),
        ),
        ...ollamaModels.map(({ name, isRemote }) => ({
          name,
          note: isRemote ? "Ollama, in the cloud" : "Ollama",
        })),
      ]
      const options: SelectOption[] = models.map(({ name, note }) => ({
        value: name,
        isCurrent: name === modelName,
        description: <Hint>{note}</Hint>,
      }))
      if (!isOllamaEnabled) {
        options.push({
          value: LOOK_FOR_OLLAMA,
          label: "Look for Ollama models",
          description: <Hint>on this computer, your browser may ask for network access</Hint>,
        })
      }
      return options
    },
    // not before the user wants it: the browser may ask for network access
    onOpen: () => {
      if (getChat().isOllamaEnabled) lookForOllama()
    },
    getFooter: () => getChat().ollamaStatus,
    run: (arg) => {
      if (arg !== LOOK_FOR_OLLAMA) return void switchModel(arg)
      getChat().update({ panel: "/model", ollamaStatus: "looking for Ollama models..." })
      lookForOllama()
    },
  },
  "/system": {
    usage: "/system [prompt | none]",
    description: "edit the system prompt",
    run: (arg) => {
      const { systemPrompt, modelName, update, note, notify } = getChat()
      if (isCompletionModel(modelName)) return notify(getCompletionNotice(modelName))
      if (!arg) {
        if (!systemPrompt) notify(<Hint>no system prompt yet, type one:</Hint>)
        return `/system ${systemPrompt}`
      }
      const newPrompt = arg === "none" ? "" : arg
      update({ systemPrompt: newPrompt })
      note("system", `system prompt: ${newPrompt || "none"}`)
    },
  },
  "/tools": {
    usage: "/tools [name | group]",
    description: "switch the tools on or off",
    staysOpen: true,
    emptyNotice: "this model can't use tools, it only continues your text",
    getOptions: () => {
      const { modelName, toolSwitches } = getChat()
      if (isCompletionModel(modelName)) return []
      const isOn = (tool: BuiltInTool) => isToolActive(tool, modelName, toolSwitches)
      return builtInTools.flatMap((tool, i) => {
        const { name, group } = tool
        const option: SelectOption = {
          value: name,
          label: group ? `  ${name}` : name,
          marker: getSwitchMarker([isOn(tool)]),
          description: (
            <>
              {tool.description}
              {tool.note && <Hint> ({tool.note})</Hint>}
              {isOn(tool) && tool.isAvailable?.() === false && (
                <Hint> ({tool.unavailableNote})</Hint>
              )}
            </>
          ),
        }
        if (!group || group === builtInTools[i - 1]?.group) return [option]
        const marker = getSwitchMarker(getGroupTools(group).map(isOn))
        return [{ value: group, marker, description: toolGroups[group] }, option]
      })
    },
    run: (arg) => {
      const { modelName, toolSwitches, update, note, notify } = getChat()
      if (isCompletionModel(modelName)) return notify(getCompletionNotice(modelName))
      const groupTools = getGroupTools(arg)
      const tools = groupTools.length ? groupTools : builtInTools.filter((t) => t.name === arg)
      if (!tools.length) return notify(`no such tool: ${arg}`)
      // a group with some tools off: switches them on
      const isOn = !tools.every((tool) => isToolActive(tool, modelName, toolSwitches))
      const switches = { ...toolSwitches, ...Object.fromEntries(tools.map((t) => [t.name, isOn])) }
      update({ toolSwitches: switches })
      const names = getActiveTools(modelName, switches).map((t) => t.name)
      note("tools", `tools: ${names.join(", ") || "none"}`)
    },
  },
  "/files": {
    usage: "/files [path]",
    description: "show or download your files and those of the model",
    emptyNotice: "no files yet: drop some here or let the model write them",
    getOptions: () => {
      const infos = getFileInfos()
      const width = Math.max(...infos.map((f) => f.size.length))
      return infos.map(({ path, size }) => ({
        value: path,
        marker: <Hint>{size.padStart(width)}</Hint>,
        description: <DownloadLink path={path}>download</DownloadLink>,
      }))
    },
    getFooter: () => {
      const infos = getFileInfos()
      if (infos.length < 2) return
      const total = formatBytes(infos.reduce((sum, f) => sum + f.bytes, 0))
      return (
        <>
          {total} in {infos.length} files · <DownloadAllLink>download all</DownloadAllLink>
        </>
      )
    },
    run: (arg) => void printFile(arg),
  },
  "/mount": {
    usage: "/mount [none]",
    description: "let the model read a local folder, e.g. a code repo (none: remove it again)",
    run: (arg) => {
      if (getChat().isRunning) return getChat().notify(BUSY_NOTICE)
      if (arg === "none") return unmountFolder()
      if (arg) return getChat().notify("pick the folder in the dialog: /mount")
      void mountFolder()
    },
  },
  "/set": {
    usage: "/set [name value]",
    description: "change the generation settings",
    getOptions: () => {
      const { options, modelName } = getChat()
      const values = {
        maxTokens: "none",
        repetitionPenalty: getBrowserModel(modelName) ? 1 : "auto", // Ollama: depends on the model
        ...getChatOptions({ modelName, options }),
      }
      return Object.entries(SETTINGS).map(([name, { key, hint }]) => ({
        value: name,
        description: (
          <>
            {String(values[key]).padEnd(6)}
            <Hint>{hint}</Hint>
          </>
        ),
      }))
    },
    run: (arg) => {
      const { options, update, note, notify } = getChat()
      const [name, text] = arg.split(/\s+/)
      if (!isSetting(name)) return notify(`no such setting: ${name}`)
      const { key, min, max } = SETTINGS[name]
      const value = key === "maxTokens" ? Math.round(Number(text)) : Number(text)
      if (!text || !(value >= min && value <= max)) {
        notify(`${name} has to be a number from ${min} to ${max}`)
        return `/set ${name} `
      }
      update({ options: { ...options, [key]: value } })
      note(name, `${name}: ${value}`)
    },
  },
  "/thinking": {
    usage: "/thinking [on | off]",
    description: "change whether the model thinks before it answers",
    getOptions: () => {
      const isOn = getChat().options.thinking !== false
      return [
        { value: "on", isCurrent: isOn },
        { value: "off", isCurrent: !isOn },
      ]
    },
    run: (arg) => {
      const { options, modelName, update, note, notify } = getChat()
      if (arg !== "on" && arg !== "off") return notify("thinking has to be on or off")
      update({ options: { ...options, thinking: arg === "on" } })
      note("thinking", `thinking: ${arg}`)
      if (!canThink(modelName)) notify(<Hint>no effect on {modelName}, it never thinks</Hint>)
      else if (!getBrowserModel(modelName)) notify(<Hint>only for models that can think</Hint>)
    },
  },
  "/trace": {
    usage: "/trace",
    description: "expand or collapse the traces of all answers",
    run: () => {
      const { showTraces, update, notify } = getChat()
      update({ showTraces: !showTraces })
      notify(`traces are now ${showTraces ? "collapsed" : "expanded"}`)
    },
  },
  "/clear": {
    usage: "/clear",
    description:
      "start a new conversation, also deletes the files in memory and removes the folder",
    run: () => {
      const { isRunning, clear, notify } = getChat()
      if (isRunning) return notify(BUSY_NOTICE)
      clear()
      resetSession()
      resetPermissions()
      files.clear() // the new conversation doesn't know about them
    },
  },
  "/help": {
    usage: "/help",
    description: "show this help",
    run: () => {
      const width = Math.max(...Object.values(commands).map((c) => c.usage.length)) + 4
      getChat().notify(
        ...Object.values(commands).map((c) => (
          <>
            <span className="text-white">{c.usage.padEnd(width)}</span>
            {c.description}
          </>
        )),
        <Hint>Drop text files anywhere to attach them</Hint>,
        <Hint>Shift+Enter starts a new line</Hint>,
        <Hint>
          Tab completes a command, @ mentions a file, ↑/↓ select an option or a previous input
        </Hint>,
        <Hint>
          Esc closes the options or stops an answer, ^C also goes back to the terminal if there is
          none
        </Hint>,
      )
    },
  },
  "/split": {
    usage: "/split",
    description: "show or hide what the model computes, next to the chat",
    run: (_arg, { toggleSplit }) => {
      const { modelName, notify } = getChat()
      const model = getBrowserModel(modelName)
      if (!model) return notify(`only for models in your browser, not for ${modelName}`)
      toggleSplit(model)
    },
  },
  "/exit": {
    usage: "/exit",
    description: "back to the terminal",
    run: (_arg, { exit }) => exit(),
  },
}

const getGroupTools = (group: string) => builtInTools.filter((t) => t.group === group)

function getSwitchMarker(switches: boolean[]) {
  const text = switches.every(Boolean) ? "on" : switches.some(Boolean) ? "some" : "off"
  return <span className={text === "off" ? "text-muted" : "text-marker"}>{text.padEnd(4)}</span>
}

// only those in memory
export const getFileInfos = () =>
  files.entries().map(([path, content]) => {
    const bytes = new TextEncoder().encode(content).length
    return { path, bytes, size: formatBytes(bytes) }
  })

// to the conversation: too long for the prompt area
async function printFile(path: string) {
  const { print, notify } = getChat()
  try {
    const content = await files.read(path)
    print(
      "", // empty line
      <DownloadLink path={path}>{path}</DownloadLink>,
      content || <Hint>the file is empty</Hint>,
    )
  } catch (e) {
    notify(getErrorMessage(e))
  }
}

// not part of TypeScript's DOM types: only in Chromium
type DirectoryPicker = (options?: {
  mode?: "read" | "readwrite"
}) => Promise<FileSystemDirectoryHandle>

async function mountFolder() {
  const { notify, note, update } = getChat()
  const { showDirectoryPicker } = window as { showDirectoryPicker?: DirectoryPicker }
  if (!showDirectoryPicker) return notify("your browser can't open folders, try Chrome or Edge")
  try {
    const handle = await showDirectoryPicker({ mode: "read" })
    notify(<Hint>reading {handle.name}...</Hint>)
    const folder = await scanFolder(handle)
    const count = folder.files.size
    files.mount(folder)
    update({ folderName: folder.name })
    note("folder", `folder: ${folder.name} (${count} text files, read-only)`)
    const hint = (
      <Hint>
        Without secrets like .env and files in .gitignore. Changes of the model stay in memory, see
        /files
      </Hint>
    )
    if (folder.isIncomplete) {
      notify(`too many files, only the first ${count} are available`, hint)
    } else notify(hint)
  } catch (e) {
    const isCanceled = e instanceof DOMException && e.name === "AbortError"
    notify(isCanceled ? "no folder selected" : getErrorMessage(e))
  }
}

function unmountFolder() {
  const { folderName, note, notify, update } = getChat()
  if (!folderName) return notify("no folder is mounted")
  files.mount(undefined)
  update({ folderName: undefined })
  note("folder", "folder: none")
}

async function switchModel(arg: string) {
  const { note, notify, isOllamaEnabled } = getChat()
  let name = getBrowserModel(arg)?.name
  // a tag can only mean Ollama, anything else may be a typo
  if (!name && (isOllamaEnabled || arg.includes(":"))) {
    try {
      const names = (await fetchOllamaModels()).map((m) => m.name)
      name = names.find((n) => n === arg || n === `${arg}:latest`)
    } catch (e) {
      return notify(getErrorMessage(e))
    }
  }
  if (!name) return notify(`no such model: ${arg}`, <Hint>/model shows all models</Hint>)
  const { modelName, model, isRunning } = getChat()
  if (isRunning) return notify(BUSY_NOTICE)
  if (model.status === "none") return notify("still starting, try again in a moment")
  if (name === modelName && model.status === "ready") return notify(`already using ${name}`)
  if (name !== modelName) note("model", `model: ${name}`)
  await selectModel(name)
}

// the error is in the footer
const lookForOllama = () => void fetchOllamaModels().catch(() => {})

async function fetchOllamaModels() {
  const { update } = getChat()
  try {
    const ollamaModels = await listOllamaModels()
    const ollamaStatus = ollamaModels.length ? undefined : "Ollama has no chat models yet"
    update({ ollamaModels, ollamaStatus })
    enableOllama()
    return ollamaModels
  } catch (e) {
    update({ ollamaModels: [], ollamaStatus: getErrorMessage(e) })
    throw e
  }
}

const isSetting = (name: string): name is keyof typeof SETTINGS => Object.hasOwn(SETTINGS, name)

const getCommand = (name: string) => (Object.hasOwn(commands, name) ? commands[name] : undefined)

// returns the next input line, if any
export function runCommand(input: string, navigation: Navigation) {
  const [name] = input.split(/\s+/)
  const arg = input.slice(name.length).trim()
  const { update, notify } = getChat()
  const command = getCommand(name)
  if (!command) {
    return notify(`unknown command: ${name}`, <Hint>type /help to see available commands</Hint>)
  }
  if (arg || !command.getOptions) return command.run(arg, navigation)
  if (command.getOptions().length) update({ panel: name })
  else notify(<Hint>{command.emptyNotice}</Hint>)
}

export interface Menu {
  command?: string // whose args are the options, otherwise the options are commands
  options: SelectOption[]
  defaultIdx: number
  footer?: ReactNode
  staysOpen?: boolean
  onOpen?: () => void
}

// The options for the current input: of the open panel, filtered by the input, or to complete a command
export function getMenu(input: string, panel?: string): Menu | undefined {
  if (panel) return getArgMenu(panel, input.trim())
  const [, name, arg] = input.match(/^(\/\S*)(?:\s+(\S*))?$/) ?? []
  if (!name) return
  if (arg !== undefined) {
    const menu = getArgMenu(name, arg)
    return menu?.options.length ? { ...menu, staysOpen: false } : undefined
  }
  const options = Object.entries(commands)
    .filter(([command]) => command.startsWith(name))
    .map(([value, { usage, description }]) => ({ value, label: usage, description }))
  return options.length ? { options, defaultIdx: 0 } : undefined
}

function getArgMenu(name: string, filter: string): Menu | undefined {
  const command = getCommand(name)
  if (!command?.getOptions) return
  const query = filter.toLowerCase()
  const options = command.getOptions().filter((o) => o.value.toLowerCase().includes(query))
  const isExact = ({ value }: SelectOption) =>
    [query, `${query}:latest`].includes(value.toLowerCase())
  const defaultIdx = options.findIndex(filter ? isExact : (o) => o.isCurrent)
  return {
    command: name,
    options,
    defaultIdx: Math.max(defaultIdx, 0),
    footer: command.getFooter?.(),
    staysOpen: command.staysOpen,
    onOpen: command.onOpen,
  }
}
