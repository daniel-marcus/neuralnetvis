import { useEffect, useRef } from "react"
import { useRouter } from "next/navigation"
import { useGlobalStore } from "@/store"
import { isEditable } from "@/utils/key-command"
import { TERMINAL_PATH } from "../terminal"
import { PromptInput, Screen, Spinner, useAutoScroll, useFrame } from "../tui"
import { getActiveTools } from "./active-tools"
import { completeCommand, Hint, runCommand } from "./commands"
import { closeSession, loadModel, openSession, sendMessage, stop } from "./session"
import { TurnView } from "./turn-view"
import { canThink, getBrowserModel, getChatOptions, type ChatItem } from "@/store/chat"
import type { ChatResult } from "@/agent/types"

const getChat = () => useGlobalStore.getState().chat

export function ChatView() {
  const items = useGlobalStore((s) => s.chat.items)
  const history = useGlobalStore((s) => s.chat.history)
  const showTraces = useGlobalStore((s) => s.chat.showTraces)
  const isRunning = useGlobalStore((s) => s.chat.isRunning)
  const modelStatus = useGlobalStore((s) => s.chat.model.status)
  const modelName = useGlobalStore((s) => s.chat.modelName)
  const inputRef = useRef<HTMLDivElement>(null)
  const { scrollRef, scrollToBottom, onScroll } = useAutoScroll()
  const router = useRouter()
  useSession()

  const exit = () => router.push(TERMINAL_PATH)
  const onInterrupt = (value: string) => {
    if (!stop() && !value) exit()
  }
  useUnfocussedCtrlC(() => onInterrupt(""))
  useEscape()

  return (
    <Screen scrollRef={scrollRef} inputRef={inputRef} onScroll={onScroll}>
      <div>
        Chat with {modelName},{" "}
        {getBrowserModel(modelName) ? "right in your browser" : "served by Ollama"}
      </div>
      <Hint>type a message, or /help to see available commands</Hint>
      {withPreviousResults(items).map(({ item, previous }) =>
        item.type === "turn" ? (
          <TurnView key={item.id} turn={item.turn} previous={previous} showTrace={showTraces} />
        ) : (
          <div key={item.id} className="min-h-lh">
            {item.content}
          </div>
        ),
      )}
      <div className="mt-[1lh]">
        <ModelStatus />
        <PromptInput
          inputRef={inputRef}
          label={<PromptLabel />}
          ariaLabel="Chat message"
          history={history}
          isMultiline
          isBusy={isRunning || modelStatus === "loading" || modelStatus === "none"}
          onSubmit={(value) => submit(value, exit)}
          onInterrupt={onInterrupt}
          onActivity={scrollToBottom}
          complete={completeCommand}
          onOptions={(_, options) => getChat().print(<Hint>{options.join("  ")}</Hint>)}
        />
        <StatusLine />
      </div>
    </Screen>
  )
}

const PromptLabel = () => <span className="text-marker font-bold">{"> "}</span>

// returns the next input line, if any
function submit(value: string, exit: () => void): string | void {
  const { model, print, addHistory } = getChat()
  const input = value.trim()
  if (input) addHistory(input)
  if (input.startsWith("/")) return runCommand(input, exit)
  if (model.status === "ready") {
    if (input) void sendMessage(input)
  } else if (model.status === "confirm" || model.status === "error") {
    if (["", "y", "yes"].includes(input.toLowerCase())) void loadModel()
    else if (["n", "no"].includes(input.toLowerCase())) exit()
    else {
      print(<Hint>load the model first</Hint>)
      return value
    }
  }
}

// the last result before each item: the context that its first prompt continues
function withPreviousResults(items: ChatItem[]) {
  let previous: ChatResult | undefined
  return items.map((item) => {
    const entry = { item, previous }
    if (item.type === "turn") {
      previous = item.turn.steps.findLast((s) => s.result)?.result ?? previous
    }
    return entry
  })
}

// the model is only in memory while the chat is open: a scene needs the GPU memory for its own
function useSession() {
  const backendReady = useGlobalStore((s) => s.backendReady)
  useEffect(() => {
    if (!backendReady) return
    void openSession()
    return closeSession
  }, [backendReady])
}

// the prompt handles ^C itself, if it is focussed
function useUnfocussedCtrlC(onCtrlC: () => void) {
  const latest = useRef(onCtrlC)
  useEffect(() => {
    latest.current = onCtrlC
  })
  useEffect(() => {
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (!e.ctrlKey || e.metaKey || e.altKey || e.key !== "c" || e.repeat) return
      // Ctrl+C is copy on Windows/Linux
      if (isEditable(document.activeElement) || window.getSelection()?.toString()) return
      e.preventDefault()
      latest.current()
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [])
}

// stops the download or the answer, wherever the focus is. Never leaves the chat, unlike ^C
function useEscape() {
  useEffect(() => {
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key !== "Escape" || e.isComposing) return
      if (stop()) e.preventDefault()
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [])
}

function ModelStatus() {
  const model = useGlobalStore((s) => s.chat.model)
  const modelName = useGlobalStore((s) => s.chat.modelName)
  if (model.status === "ready") return null
  if (model.status === "unsupported") {
    return (
      <div>
        {modelName} needs WebGPU, which is not available in this browser.{" "}
        <Hint>/model lists the models of a local Ollama server</Hint>
      </div>
    )
  }
  if (model.status === "confirm") {
    const browserModel = getBrowserModel(modelName)
    return (
      <div>
        Load {modelName}?{" "}
        {browserModel && (
          <Hint>
            {browserModel.downloadSize} download (once), ~{browserModel.gpuMemory} of GPU
            memory{" "}
          </Hint>
        )}
        [Y/n]
      </div>
    )
  }
  if (model.status === "error") {
    return (
      <div>
        Loading {modelName} failed: {model.message} <br />
        Try again? <Hint>/model switches to another one</Hint> [Y/n]
      </div>
    )
  }
  const { loadedBytes = 0, totalBytes = 0 } = model.status === "loading" ? model : {}
  return <LoadingLine name={modelName} loadedBytes={loadedBytes} totalBytes={totalBytes} />
}

const toMb = (bytes: number) => (bytes / 1e6).toFixed(0)

interface LoadingLineProps {
  name: string
  loadedBytes: number
  totalBytes: number
}

function LoadingLine({ name, loadedBytes, totalBytes }: LoadingLineProps) {
  const frame = useFrame(true)
  const isDownloading = loadedBytes < totalBytes
  return (
    <div>
      <Spinner frame={frame} /> loading <span className="text-white">{name}</span>
      {isDownloading && ` ${toMb(loadedBytes)}/${toMb(totalBytes)} MB`} <Hint>Esc to cancel</Hint>
    </div>
  )
}

function StatusLine() {
  const modelName = useGlobalStore((s) => s.chat.modelName)
  const contextLength = useGlobalStore((s) => s.chat.contextLength)
  const contextTokens = useGlobalStore((s) => s.chat.contextTokens)
  const toolSwitches = useGlobalStore((s) => s.chat.toolSwitches)
  const systemPrompt = useGlobalStore((s) => s.chat.systemPrompt)
  const temperature = useGlobalStore((s) => getChatOptions(s.chat).temperature)
  const isThinkingOff = useGlobalStore(
    (s) => s.chat.options.thinking === false && canThink(s.chat.modelName),
  )
  const numTools = getActiveTools(modelName, toolSwitches).length
  const parts = [
    modelName,
    `${contextTokens}${contextLength ? `/${contextLength}` : ""} tokens`,
    `${numTools} ${numTools === 1 ? "tool" : "tools"}`,
    `temperature ${temperature}`,
    isThinkingOff && "thinking off",
    systemPrompt && "system prompt",
  ]
  return <Hint>{parts.filter(Boolean).join(" · ")}</Hint>
}
