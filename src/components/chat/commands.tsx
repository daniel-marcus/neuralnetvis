import { listOllamaModels } from "@/agent/backends/ollama"
import { files } from "@/agent/files"
import { builtInTools } from "@/agent/tools"
import { useGlobalStore } from "@/store"
import { formatBytes } from "@/utils/helpers"
import { BROWSER_MODELS, canThink, getBrowserModel, getChatOptions } from "@/store/chat"
import { isToolActive } from "./active-tools"
import { DownloadAllLink, DownloadLink } from "./download-link"
import { selectModel } from "./session"
import type { ReactNode } from "react"
import type { Completion } from "../tui"

const getChat = () => useGlobalStore.getState().chat

export const Hint = ({ children }: { children: ReactNode }) => (
  <span className="text-muted">{children}</span>
)

interface Command {
  usage: string
  description: string
  // returns the next input line, if any
  run: (arg: string, exit: () => void) => string | void
  getArgs?: () => string[] // for the tab completion
}

const SETTINGS = {
  temperature: { key: "temperature", min: 0, max: 2, hint: "0: always the most likely token" },
  top_p: { key: "topP", min: 0.01, max: 1, hint: "only used with a temperature > 0" },
  repetition_penalty: { key: "repetitionPenalty", min: 1, max: 2, hint: "1: off" },
  max_tokens: { key: "maxTokens", min: 1, max: 8192, hint: "per answer" },
} as const

const commands: Record<string, Command> = {
  "/model": {
    usage: "/model [name]",
    description: "list the models, incl. those of a local Ollama server, or switch to one",
    getArgs: () => [...BROWSER_MODELS.map((m) => m.name), ...getChat().ollamaModels],
    run: (arg) => void (arg ? switchModel(arg) : printModels()),
  },
  "/system": {
    usage: "/system [prompt | none]",
    description: "edit the system prompt",
    run: (arg) => {
      const { systemPrompt, update, print } = getChat()
      if (!arg) {
        if (!systemPrompt) print(<Hint>no system prompt yet, type one:</Hint>)
        return `/system ${systemPrompt}`
      }
      const isNone = arg === "none"
      update({ systemPrompt: isNone ? "" : arg })
      print(isNone ? "system prompt removed" : `system prompt: ${arg}`)
    },
  },
  "/tools": {
    usage: "/tools [name]",
    description: "list the tools, or switch one on or off",
    getArgs: () => builtInTools.map((t) => t.name),
    run: (arg) => {
      const { modelName, toolSwitches, update, print } = getChat()
      if (arg) {
        const tool = builtInTools.find((t) => t.name === arg)
        if (!tool) return print(`no such tool: ${arg}`)
        const isOn = !isToolActive(tool, modelName, toolSwitches)
        update({ toolSwitches: { ...toolSwitches, [arg]: isOn } })
        return print(`${arg} is now ${isOn ? "on" : "off"}`)
      }
      const width = Math.max(...builtInTools.map((t) => t.name.length)) + 2
      print(
        ...builtInTools.map((tool) => {
          const { name, description, note } = tool
          const isOn = isToolActive(tool, modelName, toolSwitches)
          return (
            <>
              <span className={isOn ? "text-marker" : "text-muted"}>{isOn ? "on " : "off"}</span>{" "}
              <span className="text-white">{name.padEnd(width)}</span>
              {description}
              {note && <Hint> ({note})</Hint>}
            </>
          )
        }),
      )
    },
  },
  "/files": {
    usage: "/files [path]",
    description: "list the files of the model to download them, or show one",
    getArgs: () => files.list().map((f) => f.path),
    run: (arg) => (arg ? printFile(arg) : printFiles()),
  },
  "/set": {
    usage: "/set [name value]",
    description: "show or change the generation settings",
    getArgs: () => Object.keys(SETTINGS),
    run: (arg) => {
      const { options, modelName, update, print } = getChat()
      if (!arg) {
        const values = {
          maxTokens: "none",
          repetitionPenalty: getBrowserModel(modelName) ? 1 : "auto", // Ollama: depends on the model
          ...getChatOptions({ modelName, options }),
        }
        return print(
          ...Object.entries(SETTINGS).map(([name, { key, hint }]) => (
            <>
              <span className="text-white">{name.padEnd(20)}</span>
              {String(values[key]).padEnd(6)}
              <Hint>{hint}</Hint>
            </>
          )),
        )
      }
      const [name, text] = arg.split(/\s+/)
      if (!isSetting(name)) return print(`no such setting: ${name}`)
      const { key, min, max } = SETTINGS[name]
      const value = key === "maxTokens" ? Math.round(Number(text)) : Number(text)
      if (!text || !(value >= min && value <= max)) {
        return print(`${name} has to be a number from ${min} to ${max}`)
      }
      update({ options: { ...options, [key]: value } })
      print(`${name} is now ${value}`)
    },
  },
  "/thinking": {
    usage: "/thinking [on | off]",
    description: "show or change whether the model thinks before it answers",
    getArgs: () => ["on", "off"],
    run: (arg) => {
      const { options, modelName, update, print } = getChat()
      if (arg && arg !== "on" && arg !== "off") return print("thinking has to be on or off")
      if (arg) update({ options: { ...options, thinking: arg === "on" } })
      const isOn = arg ? arg === "on" : options.thinking !== false
      print(`thinking is ${arg ? "now " : ""}${isOn ? "on" : "off"}`)
      if (!canThink(modelName)) print(<Hint>no effect on {modelName}, it never thinks</Hint>)
      else if (!getBrowserModel(modelName)) print(<Hint>only for models that can think</Hint>)
    },
  },
  "/trace": {
    usage: "/trace",
    description: "expand or collapse the traces of all answers",
    run: () => {
      const { showTraces, update, print } = getChat()
      update({ showTraces: !showTraces })
      print(`traces are now ${showTraces ? "collapsed" : "expanded"}`)
    },
  },
  "/clear": {
    usage: "/clear",
    description: "start a new conversation, without the files",
    run: () => {
      getChat().clear()
      files.clear() // the model doesn't know about them anymore
    },
  },
  "/help": {
    usage: "/help",
    description: "show this help",
    run: () => {
      const width = Math.max(...Object.values(commands).map((c) => c.usage.length)) + 4
      getChat().print(
        ...Object.values(commands).map((c) => (
          <>
            <span className="text-white">{c.usage.padEnd(width)}</span>
            {c.description}
          </>
        )),
        <Hint>Shift+Enter starts a new line</Hint>,
        <Hint>Esc stops an answer, ^C also goes back to the terminal if there is none</Hint>,
      )
    },
  },
  "/exit": {
    usage: "/exit",
    description: "back to the terminal",
    run: (_arg, exit) => exit(),
  },
}

// as `ls -lh`: the sizes first
function printFiles() {
  const { print } = getChat()
  const infos = files.list().map(({ path }) => ({ path, bytes: getBytes(files.read(path)) }))
  if (!infos.length) return print(<Hint>no files yet, the model can write some</Hint>)
  const total = formatBytes(infos.reduce((sum, f) => sum + f.bytes, 0))
  const width = Math.max(total.length, ...infos.map((f) => formatBytes(f.bytes).length))
  const Size = ({ children }: { children: string }) => <Hint>{children.padStart(width)} </Hint>
  print(
    ...infos.map(({ path, bytes }) => (
      <>
        <Size>{formatBytes(bytes)}</Size> <DownloadLink path={path}>{path}</DownloadLink>
      </>
    )),
  )
  if (infos.length < 2) return
  print(
    "", // empty line
    <>
      <Size>{total}</Size> <Hint>{infos.length} files · </Hint>
      <DownloadAllLink>download all</DownloadAllLink>
    </>,
  )
}

const getBytes = (text: string) => new TextEncoder().encode(text).length

function printFile(path: string) {
  const { print } = getChat()
  try {
    print(
      files.read(path) || <Hint>the file is empty</Hint>,
      <DownloadLink path={path}>download</DownloadLink>,
    )
  } catch (e) {
    print(getErrorMessage(e))
  }
}

async function printModels() {
  const { modelName, print } = getChat()
  const models = BROWSER_MODELS.map(({ name, downloadSize }) => ({
    name,
    note: `in your browser (${downloadSize})`,
  }))
  let error: string | undefined
  try {
    models.push(...(await fetchOllamaModels()))
  } catch (e) {
    error = getErrorMessage(e)
  }
  const width = Math.max(...models.map((m) => m.name.length)) + 2
  print(
    ...models.map(({ name, note }) => (
      <>
        <span className="text-marker">{name === modelName ? "* " : "  "}</span>
        <span className="text-white">{name.padEnd(width)}</span>
        <Hint>{note}</Hint>
      </>
    )),
  )
  if (error) print(<Hint>{error}</Hint>)
}

async function switchModel(arg: string) {
  const { print } = getChat()
  let name = getBrowserModel(arg)?.name
  if (!name) {
    try {
      const names = (await fetchOllamaModels()).map((m) => m.name)
      name = names.find((n) => n === arg || n === `${arg}:latest`)
    } catch (e) {
      return print(getErrorMessage(e))
    }
  }
  if (!name) return print(`no such model: ${arg}`, <Hint>/model lists all models</Hint>)
  const { modelName, model, isRunning } = getChat()
  if (isRunning) return print("wait for the answer before switching the model")
  if (name === modelName && model.status === "ready") return print(`already using ${name}`)
  print(`model: ${name}`)
  await selectModel(name)
}

async function fetchOllamaModels() {
  const models = await listOllamaModels()
  getChat().update({ ollamaModels: models.map((m) => m.name) })
  return models.map(({ name, isRemote }) => ({
    name,
    note: isRemote ? "Ollama, in the cloud" : "Ollama",
  }))
}

const getErrorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e))

const isSetting = (name: string): name is keyof typeof SETTINGS => Object.hasOwn(SETTINGS, name)

export function runCommand(input: string, exit: () => void) {
  const [name] = input.split(/\s+/)
  const arg = input.slice(name.length).trim()
  const { print } = getChat()
  if (name !== "/clear" && name !== "/exit") {
    print(
      "",
      <>
        <span className="text-marker font-bold">{"> "}</span>
        <span className="text-white">{input}</span>
      </>,
    )
  }
  if (!Object.hasOwn(commands, name)) {
    return print(`unknown command: ${name}`, <Hint>type /help to see available commands</Hint>)
  }
  return commands[name].run(arg, exit)
}

export function completeCommand(value: string): Completion {
  const [name, arg, ...rest] = value.split(/\s+/)
  if (!value.startsWith("/") || rest.length) return { completed: value }
  const isName = arg === undefined
  const candidates = isName
    ? Object.keys(commands)
    : Object.hasOwn(commands, name)
      ? (commands[name].getArgs?.() ?? [])
      : []
  const prefix = isName ? name : arg
  const matches = candidates.filter((c) => c.startsWith(prefix))
  if (matches.length === 1) return { completed: `${isName ? "" : `${name} `}${matches[0]} ` }
  return { completed: value, options: matches.length ? matches : undefined }
}
