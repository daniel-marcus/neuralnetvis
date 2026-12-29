import { useEffect, useRef } from "react"
import { useGlobalStore } from "@/store"
import { Screen, useAutoScroll } from "../tui"
import { Hint } from "./commands"
import { ChatDock } from "./chat-dock"
import { closeSession, openSession } from "./session"
import { TurnView } from "./turn-view"
import { getBrowserModel, isCompletionModel, type BrowserModel, type ChatItem } from "@/store/chat"
import type { ChatResult } from "@/agent/types"

// the conversation, with everything else in the dock below
// splitModel: next to the scene of this model
export function ChatView({ splitModel }: { splitModel?: BrowserModel }) {
  const items = useGlobalStore((s) => s.chat.items)
  const showTraces = useGlobalStore((s) => s.chat.showTraces)
  const modelName = useGlobalStore((s) => s.chat.modelName)
  const inputRef = useRef<HTMLDivElement>(null)
  const { scrollRef, scrollToBottom, onScroll } = useAutoScroll()
  useSession(splitModel)
  const isCompletion = isCompletionModel(modelName)
  return (
    <Screen
      scrollRef={scrollRef}
      inputRef={inputRef}
      onScroll={onScroll}
      className={splitModel ? "right-[calc(100%-var(--split))]!" : undefined}
      footer={<ChatDock inputRef={inputRef} onSubmitted={scrollToBottom} />}
    >
      <div>
        {isCompletion ? "Write" : "Chat"} with {modelName},{" "}
        {getBrowserModel(modelName) ? "right in your browser" : "served by Ollama"}
      </div>
      <Hint>
        {isCompletion
          ? "type the start of a text, the model continues it. Or / to see available commands"
          : "type a message, drop text files to attach them, or / to see available commands"}
      </Hint>
      {withPreviousResults(items).map(({ item, previous }) =>
        item.type === "turn" ? (
          <TurnView key={item.id} turn={item.turn} previous={previous} showTrace={showTraces} />
        ) : (
          <div key={item.id} className="min-h-lh">
            {item.type === "note" ? <Hint>{item.content}</Hint> : item.content}
          </div>
        ),
      )}
    </Screen>
  )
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
function useSession(splitModel?: BrowserModel) {
  const backendReady = useGlobalStore((s) => s.backendReady)
  useEffect(() => {
    if (backendReady) void openSession(splitModel)
  }, [backendReady, splitModel])
  useEffect(() => closeSession, []) // not when the view changes
}
