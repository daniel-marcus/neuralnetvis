import * as tf from "@tensorflow/tfjs"
import { BrowserBackend } from "@/agent/backends/browser"
import { loadCodec } from "@/agent/backends/codec"
import { lfm2Format } from "@/agent/backends/lfm2-template"
import { lfm3Format } from "@/agent/backends/lfm3-template"
import { loadOllamaBackend } from "@/agent/backends/ollama"
import { TfjsTokenModel } from "@/agent/backends/tfjs"
import { attachFiles, findMentions } from "@/agent/attachments"
import { files } from "@/agent/files"
import { runAgent } from "@/agent/loop"
import { onQuestion } from "@/agent/questions"
import { createTurn, reduceTurn } from "@/agent/turn"
import { loadPretrained } from "@/model/load-pretrained"
import { fetchTokenizer, isModelCached } from "@/model/model-cache"
import { getModelDef } from "@/model/models"
import { useGlobalStore } from "@/store"
import {
  DEFAULT_MODEL,
  getBrowserModel,
  getChatOptions,
  type BrowserModel,
  type BrowserModelKey,
} from "@/store/chat"
import { getErrorMessage } from "@/utils/error"
import { getActiveTools } from "./active-tools"
import { showQuestion } from "./question"
import type { ChatFormat } from "@/agent/backends/chat-format"
import type { ChatBackend, Message } from "@/agent/types"

// The model of the chat, loaded while /chat is open, and its generations. The conversation is in the store

const STORAGE_KEY = "chat-model"
const OLLAMA_STORAGE_KEY = "chat-ollama"

onQuestion(showQuestion)

interface Session {
  loading?: AbortController
  running?: AbortController
  tokenModel?: TfjsTokenModel
  backend?: ChatBackend
}

let session: Session | undefined

const getChat = () => useGlobalStore.getState().chat

const FORMATS: Record<BrowserModelKey, ChatFormat> = {
  "lfm2.5-350m": lfm2Format,
  "lfm3-1.7b": lfm3Format,
}

// loads the model, if it doesn't have to be downloaded first
export async function openSession() {
  const { update } = getChat()
  const current: Session = {}
  session = current
  const modelName = readSelectedModel()
  const browserModel = getBrowserModel(modelName)
  update({ modelName, contextLength: browserModel?.contextLength })
  if (!browserModel || readStorage(OLLAMA_STORAGE_KEY)) enableOllama()
  if (!browserModel) return loadModel()
  if (tf.getBackend() !== "webgpu") return update({ model: { status: "unsupported" } })
  const isCached = await isModelCached(getModelDef(browserModel.key)!)
  if (session !== current) return
  if (isCached) await loadModel()
  else update({ model: { status: "confirm" } })
}

// for this and the next sessions, the conversation continues
export async function selectModel(name: string) {
  if (!session) return // the chat was closed in the meantime
  closeSession()
  writeStorage(STORAGE_KEY, name)
  selectedModel = name
  await openSession()
}

let selectedModel: string | undefined

function readSelectedModel() {
  selectedModel ??= readStorage(STORAGE_KEY)
  return selectedModel ?? DEFAULT_MODEL.name
}

// from now on, its models are listed without asking, also in the next sessions
export function enableOllama() {
  const { isOllamaEnabled, update } = getChat()
  if (isOllamaEnabled) return
  update({ isOllamaEnabled: true })
  writeStorage(OLLAMA_STORAGE_KEY, "on")
}

function readStorage(key: string) {
  try {
    return localStorage.getItem(key) ?? undefined
  } catch {
    // storage is blocked
  }
}

function writeStorage(key: string, value: string) {
  try {
    localStorage.setItem(key, value)
  } catch {
    // storage is blocked or full: only until the page is reloaded
  }
}

export async function loadModel() {
  const current = session
  if (!current || current.backend || current.loading) return
  const { update, modelName } = getChat()
  const loading = new AbortController()
  current.loading = loading
  update({ model: { status: "loading" } })
  try {
    const browserModel = getBrowserModel(modelName)
    if (!browserModel) {
      const backend = await loadOllamaBackend(modelName, loading.signal)
      if (loading.signal.aborted) return
      current.backend = backend
      update({ model: { status: "ready" }, contextLength: backend.contextLength })
      return
    }
    const { tokenModel, backend } = await loadBrowserBackend(
      browserModel,
      loading.signal,
      (loadedBytes, totalBytes) => {
        if (!loading.signal.aborted) {
          update({ model: { status: "loading", loadedBytes, totalBytes } })
        }
      },
    )
    if (loading.signal.aborted) return tokenModel.dispose()
    current.tokenModel = tokenModel
    current.backend = backend
    update({ model: { status: "ready" } })
  } catch (e) {
    if (loading.signal.aborted) return
    console.warn("Failed to load the chat model", e)
    update({ model: { status: "error", message: getErrorMessage(e) } })
  } finally {
    if (current.loading === loading) current.loading = undefined
  }
}

async function loadBrowserBackend(
  { key, name, contextLength }: BrowserModel,
  signal: AbortSignal,
  onProgress: (loadedBytes: number, totalBytes: number) => void,
) {
  const modelDef = getModelDef(key)!
  const codecPromise = loadCodec(fetchTokenizer(modelDef, signal))
  codecPromise.catch(() => {}) // handled below, if the model doesn't fail first
  const model = await loadPretrained(modelDef, { signal, onProgress })
  const tokenModel = new TfjsTokenModel(model)
  try {
    const codec = await codecPromise
    const options = { name, format: FORMATS[key], contextLength }
    return { tokenModel, backend: new BrowserBackend(tokenModel, codec, options) }
  } catch (e) {
    tokenModel.dispose()
    throw e
  }
}

export function closeSession() {
  session?.loading?.abort()
  session?.running?.abort()
  session?.tokenModel?.dispose()
  session = undefined
  getChat().update({ model: { status: "none" } })
}

// stops the download or the answer, false if there is nothing to stop
export function stop() {
  if (session?.loading) {
    session.loading.abort()
    session.loading = undefined // can be started again right away
    getChat().update({ model: { status: "confirm" } })
    return true
  }
  if (!session?.running || session.running.signal.aborted) return false
  session.running.abort()
  return true
}

export async function sendMessage(text: string) {
  const { backend, running } = session ?? {}
  if (!session || !backend || running) return
  const { addMessage, addTurn, updateTurn, update } = getChat()
  const controller = new AbortController()
  const current = session
  current.running = controller
  update({ isRunning: true })
  const id = addTurn(createTurn(text, findMentions(text, files))) // as typed, the model also gets the mentioned files
  try {
    const { systemPrompt, modelName, toolSwitches, options } = getChat()
    const tools = getActiveTools(modelName, toolSwitches)
    const toolNames = backend.supportsTools === false ? [] : tools.map((t) => t.name)
    addMessage({ role: "user", content: await attachFiles(text, files, toolNames) })
    const system: Message[] = systemPrompt ? [{ role: "system", content: systemPrompt }] : []
    const events = runAgent(backend, {
      messages: [...system, ...getChat().messages],
      tools,
      options: getChatOptions({ modelName, options }),
      signal: controller.signal,
    })
    for await (const event of events) {
      updateTurn(id, (turn) => reduceTurn(turn, event))
      if (event.type === "toolResult" || event.type === "retry") addMessage(event.message)
      if (event.type === "generation") {
        const { message, stats } = event.result
        addMessage(message)
        update({ contextTokens: stats.promptTokens + stats.outputTokens })
      }
    }
  } finally {
    current.running = undefined
    updateTurn(id, (turn) => ({ ...turn, isRunning: false }))
    update({ isRunning: false })
  }
}
