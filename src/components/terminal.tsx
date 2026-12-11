"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { usePathname, useRouter } from "next/navigation"
import { dummySceneStore, useCurrScene, useGlobalStore } from "@/store"
import { datasets } from "@/data/datasets"
import { getDsPath } from "@/data/dataset"
import { metadata } from "@/app/metadata"
import { isEditable } from "@/utils/key-command"
import type { KeyboardEvent, ReactNode } from "react"
import type { DatasetDef } from "@/data"

export const TERMINAL_PATH = "/terminal"

const READY_DELAY = 400 // ms to show the finished progress line before fading out
const FADE_DURATION = 500 // ms
const BAR_WIDTH = 24
const SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

const getTerminal = () => useGlobalStore.getState().terminal
const getScenePath = (slug: string) => `/play/${slug}`
const HOME_DIRS = ["~", "~/", ".", "./", "..", "../", "/home/guest"] // cd without leaving the terminal

/**
 * Minimal shell on /terminal. Rendered in App (not in the page), so that it can stay on top of
 * the scene while it is loading after "cd".
 */
export function Terminal() {
  const pathname = usePathname()
  const isPending = useGlobalStore((s) => !!s.terminal.pendingRun)
  useRouteSync(pathname)
  useCtrlC(pathname)
  if (pathname !== TERMINAL_PATH && !isPending) return null
  return <TerminalView />
}

function useRouteSync(pathname: string) {
  // runs only when the path changes, not when "cd" sets pendingRun while still on /terminal
  useEffect(() => {
    const { pendingRun, fromTerminal, update, print } = getTerminal()
    if (pathname === TERMINAL_PATH) {
      if (pendingRun) print(<span className="text-muted">cd: interrupted</span>) // back / ^C
      update({ pendingRun: undefined, fromTerminal: false })
    } else if (pendingRun && pathname !== getScenePath(pendingRun.slug)) {
      update({ pendingRun: undefined })
    } else if (fromTerminal && !pathname.startsWith("/play/")) {
      update({ fromTerminal: false })
    }
  }, [pathname])
}

// ^C from anywhere (grid, scene, loading scene) leads back to the terminal
function useCtrlC(pathname: string) {
  const router = useRouter()
  useEffect(() => {
    if (pathname === TERMINAL_PATH) return // the prompt handles ^C itself
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (!e.ctrlKey || e.metaKey || e.altKey || e.key !== "c" || e.repeat) return
      // Ctrl+C is copy on Windows/Linux
      if (isEditable(document.activeElement) || window.getSelection()?.toString()) return
      e.preventDefault()
      // a loading run was pushed from /terminal: go back (useRouteSync prints the interruption)
      if (getTerminal().pendingRun) router.back()
      else router.push(TERMINAL_PATH)
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [pathname, router])
}

function TerminalView() {
  const lines = useGlobalStore((s) => s.terminal.lines)
  const pendingRun = useGlobalStore((s) => s.terminal.pendingRun)
  const scrollRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLDivElement>(null)
  const [isLeaving, setIsLeaving] = useState(false)

  useBanner()
  useBodyScrollLock()

  const onReady = useCallback(() => {
    const { pendingRun: run, print, update } = getTerminal()
    if (!run) return
    const dsDef = findProject(run.slug)
    const secs = ((Date.now() - run.startTime) / 1000).toFixed(1)
    print(
      <>
        <span className="text-marker">✓</span> {dsDef?.name ?? run.slug} ready{" "}
        <span className="text-muted">({secs}s)</span>
      </>,
    )
    setTimeout(() => setIsLeaving(true), READY_DELAY)
    setTimeout(() => {
      if (getTerminal().pendingRun === run) update({ pendingRun: undefined })
      setIsLeaving(false)
    }, READY_DELAY + FADE_DURATION)
  }, [])

  const scrollToBottom = useCallback(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [])
  useLayoutEffect(scrollToBottom, [lines, pendingRun, scrollToBottom])

  const focusInput = () => {
    if (window.getSelection()?.toString()) return // allow copying output
    inputRef.current?.focus({ preventScroll: true })
  }

  return (
    <div
      ref={scrollRef}
      className={`fixed inset-0 z-40 overflow-y-auto bg-background text-foreground p-main whitespace-pre-wrap wrap-break-word cursor-text transition-opacity ease-in-out ${
        isLeaving ? "opacity-0 pointer-events-none" : ""
      }`}
      style={{ transitionDuration: `${FADE_DURATION}ms` }}
      onClick={focusInput}
    >
      {lines.map((line) => (
        <div key={line.id} className="min-h-lh">
          {line.content}
        </div>
      ))}
      {pendingRun ? (
        !isLeaving && <RunProgress slug={pendingRun.slug} onReady={onReady} />
      ) : (
        <PromptInput inputRef={inputRef} onChange={scrollToBottom} />
      )}
    </div>
  )
}

// Prompt

const PromptLabel = () => (
  <>
    <span className="font-bold">
      <span className="text-marker">guest@neuralnetvis</span>:<span className="text-white">~</span>$
    </span>{" "}
  </>
)

const Echo = ({ cmd, suffix }: { cmd: string; suffix?: ReactNode }) => (
  <>
    <PromptLabel />
    <span className="text-white">{cmd}</span>
    {suffix}
  </>
)

interface PromptInputProps {
  inputRef: React.RefObject<HTMLDivElement | null>
  onChange: () => void
}

function PromptInput({ inputRef, onChange }: PromptInputProps) {
  const router = useRouter()
  const [value, setValue] = useState("")
  const [caret, setCaret] = useState(0)
  const [isFocused, setIsFocused] = useState(true)
  const histIdx = useRef<number | null>(null) // position while browsing the history
  const draft = useRef("") // typed line before browsing the history

  // the editable element is uncontrolled: read from / write to the DOM directly
  const readInput = () => {
    const el = inputRef.current
    if (!el) return
    const text = el.textContent ?? ""
    const newValue = text.replace(/\r?\n/g, " ") // e.g. pasted multi-line text
    if (newValue !== text) return setInput(newValue)
    setValue(newValue)
    setCaret(getCaret(el) ?? newValue.length)
  }

  const setInput = (newValue: string) => {
    setValue(newValue)
    setCaret(newValue.length)
    const el = inputRef.current
    if (!el) return
    el.textContent = newValue
    placeCaret(el, newValue.length)
  }

  useEffect(onChange, [value, onChange])

  useEffect(() => {
    const el = inputRef.current
    el?.focus({ preventScroll: true })
    const onSelectionChange = () => {
      if (!el || document.activeElement !== el) return
      const pos = getCaret(el)
      if (pos !== null) setCaret(pos)
    }
    document.addEventListener("selectionchange", onSelectionChange)
    return () => document.removeEventListener("selectionchange", onSelectionChange)
  }, [inputRef])

  const browseHistory = (dir: -1 | 1) => {
    const { history } = getTerminal()
    if (!history.length) return
    const curr = histIdx.current
    if (curr === null && dir === 1) return
    if (curr === null) draft.current = value
    const next = (curr ?? history.length) + dir
    if (next < 0) return
    if (next >= history.length) {
      histIdx.current = null
      setInput(draft.current)
    } else {
      histIdx.current = next
      setInput(history[next])
    }
  }

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const { print, clear } = getTerminal()
    if (e.key === "Enter") {
      e.preventDefault()
      histIdx.current = null
      setInput("")
      execute(value, router)
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault()
      browseHistory(e.key === "ArrowUp" ? -1 : 1)
    } else if (e.key === "Tab") {
      e.preventDefault()
      const { completed, options } = complete(value)
      if (options) print(<Echo cmd={value} />, options.join("  "))
      if (completed !== value) setInput(completed)
    } else if (e.ctrlKey && e.key === "c") {
      e.preventDefault()
      print(<Echo cmd={value} suffix="^C" />)
      histIdx.current = null
      setInput("")
    } else if (e.ctrlKey && e.key === "l") {
      e.preventDefault()
      clear()
    } else if (e.ctrlKey && e.key === "u") {
      e.preventDefault()
      setInput(value.slice(caret))
    }
  }

  const before = value.slice(0, caret)
  const atCaret = value[caret] ?? " "
  const after = value.slice(caret + 1)
  return (
    <div className="relative">
      <PromptLabel />
      <span className="text-white">
        {before}
        <span className="relative">
          {atCaret}
          <span
            key={`${value}-${caret}`} // keep the cursor solid while typing
            aria-hidden
            className={`absolute inset-0 ${
              isFocused
                ? "bg-foreground mix-blend-difference animate-blink [animation-delay:500ms] motion-reduce:animate-none"
                : "outline outline-foreground -outline-offset-1"
            }`}
          />
        </span>
        {after}
      </span>
      {/* hidden editable div instead of input/textarea: password managers (e.g. the iCloud Passwords
          extension) offer AutoFill on any form field, regardless of autoComplete="off" */}
      <div
        ref={inputRef}
        contentEditable="plaintext-only"
        suppressContentEditableWarning
        role="textbox"
        aria-label="Terminal input"
        className="absolute inset-0 opacity-0 text-base whitespace-pre overflow-hidden caret-transparent cursor-text outline-none"
        onInput={() => {
          histIdx.current = null
          readInput()
        }}
        onKeyDown={onKeyDown}
        onFocus={() => setIsFocused(true)}
        onBlur={() => setIsFocused(false)}
        autoCapitalize="off"
        autoCorrect="off"
        spellCheck={false}
        inputMode="text"
        enterKeyHint="go"
      />
    </div>
  )
}

// caret position as text offset within the element (null if the selection is outside)
function getCaret(el: HTMLElement) {
  const sel = window.getSelection()
  if (!sel?.rangeCount || !sel.focusNode || !el.contains(sel.focusNode)) return null
  const range = document.createRange()
  range.selectNodeContents(el)
  range.setEnd(sel.focusNode, sel.focusOffset)
  return range.toString().length
}

function placeCaret(el: HTMLElement, pos: number) {
  if (document.activeElement !== el) return
  const sel = window.getSelection()
  const range = document.createRange()
  const node = el.firstChild
  if (node?.nodeType === Node.TEXT_NODE)
    range.setStart(node, Math.min(pos, node.textContent?.length ?? 0))
  else range.setStart(el, 0)
  range.collapse(true)
  sel?.removeAllRanges()
  sel?.addRange(range)
}

// Commands

type Router = ReturnType<typeof useRouter>

interface Command {
  usage: string
  description: string
  run: (args: string[], router: Router) => void
  hidden?: boolean // easter eggs: not listed in help, not tab-completed
}

const commands: Record<string, Command> = {
  ls: {
    usage: "ls",
    description: "list available projects",
    run: () => {
      const projects = getProjects()
      const width = Math.max(...projects.map((d) => d.key.length)) + 2
      getTerminal().print(
        ...projects.map((d) => (
          <>
            <span className="text-white">{d.key.padEnd(width)}</span>
            <span className="text-muted">{(d.isModelDs ? "model" : "dataset").padEnd(9)}</span>
            {d.description}
          </>
        )),
      )
    },
  },
  cd: {
    usage: "cd <slug>",
    description: "open a project",
    run: ([arg], router) => {
      const { print, update } = getTerminal()
      if (!arg || HOME_DIRS.includes(arg)) return // already home
      const slug = toSlug(arg)
      const dsDef = findProject(slug)
      if (!dsDef) return print(`cd: no such file or directory: ${slug}`, LS_HINT)
      update({ pendingRun: { slug: dsDef.key, startTime: Date.now() }, fromTerminal: true })
      router.push(getDsPath(dsDef))
    },
  },
  info: {
    usage: "info <slug>",
    description: "show details about a project",
    run: ([arg]) => {
      const { print } = getTerminal()
      if (!arg) return print("usage: info <slug>")
      const slug = toSlug(arg)
      const dsDef = findProject(slug)
      if (!dsDef) return print(`info: no such project: ${slug}`, LS_HINT)
      print(...getProjectInfo(dsDef))
    },
  },
  ui: {
    usage: "ui",
    description: "switch to the graphical interface",
    run: (_args, router) => router.push("/"), // cover is skipped: introDone is set on non-root paths
  },
  clear: {
    usage: "clear",
    description: "clear the screen",
    run: () => getTerminal().clear(),
  },
  help: {
    usage: "help",
    description: "show this help",
    run: () => {
      const visible = Object.values(commands).filter((c) => !c.hidden)
      const width = Math.max(...visible.map((c) => c.usage.length)) + 4
      getTerminal().print(
        ...visible.map((c) => (
          <>
            {"  "}
            <span className="text-white">{c.usage.padEnd(width)}</span>
            {c.description}
          </>
        )),
      )
    },
  },

  // Easter eggs
  whoami: {
    usage: "whoami",
    description: "print the user name",
    hidden: true,
    run: () => getTerminal().print("guest"),
  },
  pwd: {
    usage: "pwd",
    description: "print the working directory",
    hidden: true,
    run: () => getTerminal().print("/home/guest"),
  },
  date: {
    usage: "date",
    description: "print the date",
    hidden: true,
    run: () => getTerminal().print(new Date().toString()),
  },
  echo: {
    usage: "echo [text]",
    description: "print text",
    hidden: true,
    run: (args) => getTerminal().print(args.join(" ").replace(/["']/g, "")),
  },
  sudo: {
    usage: "sudo <command>",
    description: "run a command as root",
    hidden: true,
    run: () =>
      getTerminal().print(
        "[sudo] password for guest: ",
        "guest is not in the sudoers file. This incident will be reported.",
      ),
  },
  rm: {
    usage: "rm <file>",
    description: "remove files",
    hidden: true,
    run: (args) => {
      const { print } = getTerminal()
      const flags = args.filter((a) => a.startsWith("-"))
      const files = args.filter((a) => !a.startsWith("-"))
      const isRecursive = flags.some((f) => /^-[a-z]*r/i.test(f) || f === "--recursive")
      if (!files.length) return print("rm: missing operand")
      if (isRecursive && files.some((f) => f === "/" || f === "/*")) {
        if (flags.includes("--no-preserve-root")) {
          return print("rm: nice try.", <Hint>the neurons are staying where they are</Hint>)
        }
        return print(
          "rm: it is dangerous to operate recursively on '/'",
          "rm: use --no-preserve-root to override this failsafe",
        )
      }
      print(...files.map((f) => `rm: cannot remove '${f}': Permission denied`))
    },
  },
}

function execute(raw: string, router: Router) {
  const { print, addHistory } = getTerminal()
  print(<Echo cmd={raw} />)
  const input = raw.trim()
  if (!input) return
  addHistory(input)
  const [name, ...args] = input.split(/\s+/)
  const command = commands[name]
  if (!command) return print(`${name}: command not found`)
  command.run(args, router)
}

function complete(value: string): { completed: string; options?: string[] } {
  const parts = value.trimStart().split(/\s+/)
  const isCd = parts[0] === "cd"
  const candidates =
    parts.length === 1
      ? Object.keys(commands).filter((name) => !commands[name].hidden)
      : parts.length === 2 && (isCd || parts[0] === "info")
        ? getProjects().map((d) => d.key)
        : []
  const prefix = parts.at(-1) ?? ""
  const matches = candidates.filter((c) => c.startsWith(prefix))
  const base = parts.slice(0, -1).join(" ")
  const withBase = (word: string) => (base ? `${base} ${word}` : word)
  if (matches.length === 1) return { completed: `${withBase(matches[0])}${isCd ? "/" : " "}` }
  if (matches.length > 1) {
    const common = commonPrefix(matches)
    if (common.length > prefix.length) return { completed: withBase(common) }
    return { completed: value, options: matches }
  }
  return { completed: value }
}

function commonPrefix(words: string[]) {
  return words.reduce((acc, w) => {
    let i = 0
    while (i < acc.length && acc[i] === w[i]) i++
    return acc.slice(0, i)
  })
}

function getProjects(): DatasetDef[] {
  const { isDebug } = useGlobalStore.getState()
  return datasets.filter((d) => !d.disabled || isDebug)
}

function findProject(slug: string) {
  return getProjects().find((d) => d.key === slug)
}

const toSlug = (arg: string) => arg.replace(/\/+$/, "") // e.g. "mnist/" from tab completion

const Hint = ({ children }: { children: ReactNode }) => (
  <span className="text-muted">{children}</span>
)

const LS_HINT = <Hint>type &apos;ls&apos; to list projects</Hint>

// Project info

const INFO_KEY_WIDTH = 11
const MAX_LIST_ITEMS = 6

function getProjectInfo(d: DatasetDef): ReactNode[] {
  const { model } = d
  const rows: [string, ReactNode][] = [
    ["type", d.isModelDs ? "model" : "dataset"],
    ["task", d.task === "nextToken" ? "next-token prediction" : d.task],
    ["input", formatInput(d)],
    ["output", formatOutput(d)],
  ]
  if (d.tokenizerName) rows.push(["tokenizer", d.tokenizerName])
  if (model) rows.push(["model", `${model.name ?? model.key} v${model.version}`])
  if (model?.sourceUrl) rows.push(["source", <Link key="source" href={model.sourceUrl} />])
  if (d.loraTraining) rows.push(["training", "LoRA adapters on your own texts"])
  rows.push(["version", d.version.toISOString().slice(0, 10)])
  rows.push(["about", <Link key="about" href={d.aboutUrl} />])
  return [
    <>
      <span className="text-white font-bold">{d.name}</span>
      <span className="text-muted"> — </span>
      {d.description}
    </>,
    ...rows.map(([key, value]) => (
      <>
        {"  "}
        <span className="text-muted">{key.padEnd(INFO_KEY_WIDTH)}</span>
        {value}
      </>
    )),
  ]
}

function formatInput(d: DatasetDef) {
  if (d.task === "nextToken") return `${d.inputDims[0]} tokens (context length)`
  const dims = d.inputDims.join("×")
  if (!d.inputLabels?.length) return dims
  return `${pluralize(d.inputLabels.length, "feature")}: ${formatList(d.inputLabels)}`
}

function formatOutput(d: DatasetDef) {
  if (d.task === "nextToken") return "token probabilities over the vocabulary"
  const labels = d.outputLabels
  const noun = d.task === "classification" ? "class" : "value"
  return `${pluralize(labels.length, noun)}: ${formatList(labels)}`
}

const pluralize = (n: number, noun: string) =>
  `${n} ${n === 1 ? noun : noun.endsWith("s") ? `${noun}es` : `${noun}s`}`

function formatList(items: string[]) {
  const shown = items.slice(0, MAX_LIST_ITEMS).join(", ")
  return items.length > MAX_LIST_ITEMS ? `${shown}, …` : shown
}

const Link = ({ href }: { href: string }) => (
  <a href={href} target="_blank" rel="noopener noreferrer" className="underline">
    {href}
  </a>
)

// Loading progress of "cd"

function RunProgress({ slug, onReady }: { slug: string; onReady: () => void }) {
  const scene = useGlobalStore((s) => s.scene)
  const hasModel = useCurrScene((s) => !!s.model)
  const isReady = scene !== dummySceneStore && hasModel
  const percent = useGlobalStore((s) => s.status.getPercent())
  const frame = useFrame(!isReady)
  useEffect(() => {
    if (isReady) onReady()
  }, [isReady, onReady])

  const p = isReady ? 1 : typeof percent === "number" && percent >= 0 ? percent : null
  return (
    <div>
      <span className="text-marker">{SPINNER[frame % SPINNER.length]}</span> loading{" "}
      <span className="text-white">{slug}</span> [
      {p === null ? <IndeterminateBar frame={frame} /> : <Bar percent={p} />}]
      {p !== null && ` ${Math.round(p * 100)}%`.padStart(5)} <Hint>^C to cancel</Hint>
    </div>
  )
}

const Bar = ({ percent }: { percent: number }) => {
  const filled = Math.round(percent * BAR_WIDTH)
  return (
    <>
      <span className="text-marker">{"█".repeat(filled)}</span>
      {"░".repeat(BAR_WIDTH - filled)}
    </>
  )
}

// a block bouncing back and forth while there is no progress to show
const IndeterminateBar = ({ frame }: { frame: number }) => {
  const blockWidth = 4
  const range = BAR_WIDTH - blockWidth
  const pos = Math.abs((frame % (2 * range)) - range)
  return (
    <>
      {"░".repeat(range - pos)}
      <span className="text-marker">{"█".repeat(blockWidth)}</span>
      {"░".repeat(pos)}
    </>
  )
}

function useFrame(isRunning: boolean, interval = 80) {
  const [frame, setFrame] = useState(0)
  useEffect(() => {
    if (!isRunning) return
    const id = setInterval(() => setFrame((f) => f + 1), interval)
    return () => clearInterval(id)
  }, [isRunning, interval])
  return frame
}

// Misc

let bannerShown = false

function useBanner() {
  useEffect(() => {
    if (bannerShown) return
    bannerShown = true
    getTerminal().print(
      `${metadata.title as string} v${process.env.APP_VERSION}`,
      <Hint>type &apos;help&apos; to see available commands</Hint>,
      "",
    )
  }, [])
}

function useBodyScrollLock() {
  useEffect(() => {
    document.body.classList.add("overflow-hidden")
    return () => document.body.classList.remove("overflow-hidden")
  }, [])
}
