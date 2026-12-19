import type { ReactNode } from "react"
import type { StateCreator } from "zustand"
import type { Turn } from "@/agent/turn"
import type { ChatOptions, Message } from "@/agent/types"

export type ChatItem =
  | { id: number; type: "turn"; turn: Turn }
  | { id: number; type: "output"; content: ReactNode } // of commands

type ChatModelState =
  | { status: "none" | "unsupported" | "confirm" | "ready" } // confirm: asks before the download
  | { status: "loading"; loadedBytes?: number; totalBytes?: number }
  | { status: "error"; message: string }

interface ChatState {
  items: ChatItem[] // as shown
  messages: Message[] // as seen by the model, without the system prompt
  contextTokens: number // of the last answer
  systemPrompt: string
  options: ChatOptions
  disabledTools: string[]
  showTraces: boolean
  history: string[] // previous inputs, oldest first
  model: ChatModelState
  isRunning: boolean
}

export interface ChatSlice {
  chat: ChatState & {
    update: (update: Partial<ChatState>) => void
    print: (...contents: ReactNode[]) => void
    addTurn: (turn: Turn) => ChatItem["id"]
    updateTurn: (id: ChatItem["id"], update: (turn: Turn) => Turn) => void
    addMessage: (message: Message) => void
    addHistory: (input: string) => void
    clear: () => void // new conversation, keeps the settings
  }
}

let itemId = 0

export const createChatSlice: StateCreator<ChatSlice> = (set) => {
  const update = (getUpdate: (chat: ChatState) => Partial<ChatState>) =>
    set(({ chat }) => ({ chat: { ...chat, ...getUpdate(chat) } }))
  return {
    chat: {
      items: [],
      messages: [],
      contextTokens: 0,
      systemPrompt: "",
      options: { temperature: 0, topP: 0.9 },
      disabledTools: [],
      showTraces: false,
      history: [],
      model: { status: "none" },
      isRunning: false,
      update: (values) => update(() => values),
      print: (...contents) =>
        update(({ items }) => ({
          items: [
            ...items,
            ...contents.map((content) => ({ id: itemId++, type: "output" as const, content })),
          ],
        })),
      addTurn: (turn) => {
        const id = itemId++
        update(({ items }) => ({ items: [...items, { id, type: "turn", turn }] }))
        return id
      },
      updateTurn: (id, updateTurn) =>
        update(({ items }) => ({
          items: items.map((item) =>
            item.id === id && item.type === "turn"
              ? { ...item, turn: updateTurn(item.turn) }
              : item,
          ),
        })),
      addMessage: (message) => update(({ messages }) => ({ messages: [...messages, message] })),
      addHistory: (input) =>
        update(({ history }) => ({
          history: history.at(-1) === input ? history : [...history, input],
        })),
      clear: () => update(() => ({ items: [], messages: [], contextTokens: 0 })),
    },
  }
}
