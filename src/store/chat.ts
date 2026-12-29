import type { ReactNode } from "react"
import type { StateCreator } from "zustand"
import type { OllamaModel } from "@/agent/backends/ollama"
import type { Question } from "@/agent/questions"
import type { Turn } from "@/agent/turn"
import type { ChatOptions, Message } from "@/agent/types"
import type { ModelKey } from "@/model/models"

// These run in the browser, any other model with Ollama (names with a tag: name:tag)
export type BrowserModelKey = Extract<
  ModelKey,
  "lfm2.5-350m" | "lfm3-1.7b" | "gpt2" | "tinystories"
>

export interface BrowserModel {
  key: BrowserModelKey
  name: string
  downloadSize: string
  gpuMemory: string
  contextLength: number
  options: ChatOptions
  canThink?: boolean // before the answer, see /thinking
  isCompletion?: boolean // continues a text, see ChatFormat
  isHidden?: boolean // not listed in /model, only useful next to its scene
}

// up to the end of the context. As in the text area: the most likely tokens would soon repeat themselves
const COMPLETION_OPTIONS: ChatOptions = { temperature: 0.8, topP: 0.9, maxTokens: 256 }

export const BROWSER_MODELS: BrowserModel[] = [
  {
    key: "lfm2.5-350m",
    name: "LFM2.5-350M",
    downloadSize: "222 MB",
    gpuMemory: "0.8 GB",
    contextLength: 2048, // checked up to this length, see ml-notebooks/lfm2_tools.py
    options: { temperature: 0, topP: 0.9, maxTokens: 512 },
  },
  {
    key: "lfm3-1.7b",
    name: "LFM3-1.7B",
    downloadSize: "991 MB",
    gpuMemory: "3.3 GB", // with a full context (KV cache of the prompt and the answer: ~1.6 GB)
    contextLength: 32768,
    // recommended in generation_config.json (also top_k 50, hardly matters at this temperature). Thinks first
    options: { temperature: 0.1, topP: 1, repetitionPenalty: 1.1, maxTokens: 2048 },
    canThink: true,
  },
  {
    key: "gpt2",
    name: "GPT-2",
    downloadSize: "548 MB",
    gpuMemory: "0.6 GB",
    contextLength: 256, // as in the scene, the original model has 1024
    options: COMPLETION_OPTIONS,
    isCompletion: true,
  },
  {
    key: "tinystories",
    name: "TinyStories-3M",
    downloadSize: "12 MB",
    gpuMemory: "0.1 GB",
    contextLength: 256,
    options: COMPLETION_OPTIONS,
    isCompletion: true,
    isHidden: true,
  },
]
export const DEFAULT_MODEL = BROWSER_MODELS[0]

export const getBrowserModel = (name: string) =>
  BROWSER_MODELS.find((m) => m.name.toLowerCase() === name.toLowerCase())

export const isCompletionModel = (modelName: string) => !!getBrowserModel(modelName)?.isCompletion

// Ollama: depends on the model, not known here
export const canThink = (modelName: string) => {
  const model = getBrowserModel(modelName)
  return !model || !!model.canThink
}

const OLLAMA_OPTIONS: ChatOptions = { temperature: 0, topP: 0.9 } // no limit for maxTokens

// as set by the user, otherwise the defaults of the model
export const getChatOptions = ({
  modelName,
  options,
}: Pick<ChatState, "modelName" | "options">) => ({
  ...(getBrowserModel(modelName)?.options ?? OLLAMA_OPTIONS),
  ...options,
})

export type ChatItem =
  | { id: number; type: "turn"; turn: Turn }
  | { id: number; type: "output"; content: ReactNode } // of commands
  | { id: number; type: "note"; key: string; content: ReactNode } // a changed setting, see note

type ChatModelState =
  | { status: "none" | "unsupported" | "confirm" | "ready" } // confirm: asks before the download
  | { status: "loading"; loadedBytes?: number; totalBytes?: number }
  | { status: "error"; message: string }

interface ChatState {
  items: ChatItem[] // as shown
  messages: Message[] // as seen by the model, without the system prompt
  contextTokens: number // of the last answer
  systemPrompt: string
  options: ChatOptions // only what the user has changed, see getChatOptions
  toolSwitches: Record<string, boolean> // only what the user has changed, see isToolActive
  showTraces: boolean
  history: string[] // previous inputs, oldest first
  modelName: string
  contextLength?: number // of the model, undefined: not known yet
  isOllamaEnabled: boolean // the user wants to use it: may ask for network access without further notice
  ollamaModels: OllamaModel[] // as last listed
  ollamaStatus?: string // of the last listing, if there is something to tell, e.g. an error
  panel?: string // the command whose options are shown at the prompt
  notice?: ReactNode[] // lines at the prompt until the next input, not part of the conversation
  question?: Question & { answer: (text: string) => void } // of the model, waits for the user
  folderName?: string // of the mounted folder, see FileStore.mount
  model: ChatModelState
  isRunning: boolean
}

export interface ChatSlice {
  chat: ChatState & {
    update: (update: Partial<ChatState>) => void
    print: (...contents: ReactNode[]) => void
    note: (key: string, content: ReactNode) => void // replaces one with the same key since the last turn
    notify: (...lines: ReactNode[]) => void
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
      options: {},
      toolSwitches: {},
      showTraces: false,
      history: [],
      modelName: DEFAULT_MODEL.name,
      contextLength: DEFAULT_MODEL.contextLength,
      isOllamaEnabled: false,
      ollamaModels: [],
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
      note: (key, content) =>
        update(({ items }) => {
          const start = items.findLastIndex((item) => item.type !== "note") + 1
          const kept = items.filter(
            (item, i) => i < start || item.type !== "note" || item.key !== key,
          )
          return { items: [...kept, { id: itemId++, type: "note", key, content }] }
        }),
      notify: (...lines) => update(() => ({ notice: lines })),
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
      clear: () =>
        update(() => ({ items: [], messages: [], contextTokens: 0, folderName: undefined })),
    },
  }
}
