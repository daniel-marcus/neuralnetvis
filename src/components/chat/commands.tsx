import { builtInTools } from "@/agent/tools"
import { useGlobalStore } from "@/store"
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
  max_tokens: { key: "maxTokens", min: 1, max: 2048, hint: "per answer" },
} as const
const DEFAULT_MAX_TOKENS = 512 // as in Lfm2Backend

const commands: Record<string, Command> = {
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
      const { disabledTools, update, print } = getChat()
      if (arg) {
        if (!builtInTools.some((t) => t.name === arg)) return print(`no such tool: ${arg}`)
        const isOn = !disabledTools.includes(arg)
        update({
          disabledTools: isOn ? [...disabledTools, arg] : disabledTools.filter((n) => n !== arg),
        })
        return print(`${arg} is now ${isOn ? "off" : "on"}`)
      }
      const width = Math.max(...builtInTools.map((t) => t.name.length)) + 2
      print(
        ...builtInTools.map(({ name, description, note }) => {
          const isOn = !disabledTools.includes(name)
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
  "/set": {
    usage: "/set [name value]",
    description: "show or change the generation settings",
    getArgs: () => Object.keys(SETTINGS),
    run: (arg) => {
      const { options, update, print } = getChat()
      if (!arg) {
        const values = { maxTokens: DEFAULT_MAX_TOKENS, ...options }
        return print(
          ...Object.entries(SETTINGS).map(([name, { key, hint }]) => (
            <>
              <span className="text-white">{name.padEnd(13)}</span>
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
    description: "start a new conversation",
    run: () => getChat().clear(),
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
        <Hint>^C stops an answer, or goes back to the terminal</Hint>,
      )
    },
  },
  "/exit": {
    usage: "/exit",
    description: "back to the terminal",
    run: (_arg, exit) => exit(),
  },
}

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
