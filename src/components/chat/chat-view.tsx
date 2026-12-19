import { useEffect, useRef } from "react"
import { useRouter } from "next/navigation"
import { useGlobalStore } from "@/store"
import { isEditable } from "@/utils/key-command"
import { TERMINAL_PATH } from "../terminal"
import { PromptInput, Screen, Spinner, useAutoScroll, useFrame } from "../tui"
import { completeCommand, Hint, runCommand } from "./commands"
import {
  closeSession,
  CONTEXT_LENGTH,
  DOWNLOAD_SIZE,
  getActiveTools,
  loadModel,
  MODEL_NAME,
  openSession,
  sendMessage,
  stop,
} from "./session"
import { TurnView } from "./turn-view"
import type { ChatResult } from "@/agent/types"
import type { ChatItem } from "@/store/chat"

const getChat = () => useGlobalStore.getState().chat

export function ChatView() {
  const items = useGlobalStore((s) => s.chat.items)
  const history = useGlobalStore((s) => s.chat.history)
  const showTraces = useGlobalStore((s) => s.chat.showTraces)
  const isRunning = useGlobalStore((s) => s.chat.isRunning)
  const modelStatus = useGlobalStore((s) => s.chat.model.status)
  const inputRef = useRef<HTMLDivElement>(null)
  const { scrollRef, scrollToBottom, onScroll } = useAutoScroll()
  const router = useRouter()
  useSession()

  const exit = () => router.push(TERMINAL_PATH)
  const onInterrupt = (value: string) => {
    if (!stop() && !value) exit()
  }
  useUnfocussedCtrlC(() => onInterrupt(""))

  return (
    <Screen scrollRef={scrollRef} inputRef={inputRef} onScroll={onScroll}>
      <div>Chat with {MODEL_NAME}, right in your browser</div>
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

function ModelStatus() {
  const model = useGlobalStore((s) => s.chat.model)
  if (model.status === "ready") return null
  if (model.status === "unsupported") {
    return <div>This chat needs WebGPU, which is not available in this browser.</div>
  }
  if (model.status === "confirm") {
    return (
      <div>
        Load {MODEL_NAME}? <Hint>{DOWNLOAD_SIZE} download (once), ~2 GB of GPU memory</Hint> [Y/n]
      </div>
    )
  }
  if (model.status === "error") {
    return <div>Loading the model failed: {model.message}. Try again? [Y/n]</div>
  }
  const { loadedBytes = 0, totalBytes = 0 } = model.status === "loading" ? model : {}
  return <LoadingLine loadedBytes={loadedBytes} totalBytes={totalBytes} />
}

const toMb = (bytes: number) => (bytes / 1e6).toFixed(0)

function LoadingLine({ loadedBytes, totalBytes }: { loadedBytes: number; totalBytes: number }) {
  const frame = useFrame(true)
  const isDownloading = loadedBytes < totalBytes
  return (
    <div>
      <Spinner frame={frame} /> loading <span className="text-white">{MODEL_NAME}</span>
      {isDownloading && ` ${toMb(loadedBytes)}/${toMb(totalBytes)} MB`} <Hint>^C to cancel</Hint>
    </div>
  )
}

function StatusLine() {
  const contextTokens = useGlobalStore((s) => s.chat.contextTokens)
  const disabledTools = useGlobalStore((s) => s.chat.disabledTools)
  const systemPrompt = useGlobalStore((s) => s.chat.systemPrompt)
  const temperature = useGlobalStore((s) => s.chat.options.temperature)
  const numTools = getActiveTools(disabledTools).length
  const parts = [
    MODEL_NAME,
    `${contextTokens}/${CONTEXT_LENGTH} tokens`,
    `${numTools} ${numTools === 1 ? "tool" : "tools"}`,
    `temperature ${temperature}`,
    systemPrompt && "system prompt",
  ]
  return <Hint>{parts.filter(Boolean).join(" · ")}</Hint>
}
