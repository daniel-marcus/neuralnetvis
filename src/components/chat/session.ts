import * as tf from "@tensorflow/tfjs"
import { BrowserBackend } from "@/agent/backends/browser"
import { loadCodec, type TokenCodec } from "@/agent/backends/codec"
import { lfm2Format } from "@/agent/backends/lfm2-template"
import { lfm3Format } from "@/agent/backends/lfm3-template"
import { loadOllamaBackend } from "@/agent/backends/ollama"
import { TfjsTokenModel, type TokenModelTap } from "@/agent/backends/tfjs"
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
  usesSceneModel?: boolean // the scene disposes it
}

let sceneTap: TokenModelTap | undefined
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

// split view: with the model that the scene has already loaded
export async function openSceneSession(model: tf.LayersModel) {
  closeSession()
  const { update } = getChat()
  const browserModel = SCENE_MODEL
  const loading = new AbortController()
  const tokenModel = new TfjsTokenModel(model)
  tokenModel.setTap(sceneTap)
  const current: Session = { loading, tokenModel, usesSceneModel: true }
  session = current
  const { name, contextLength } = browserModel
  update({ modelName: name, contextLength, model: { status: "loading" } })
  try {
    const codec = await loadCodec(fetchTokenizer(getModelDef(browserModel.key)!, loading.signal))
    if (session !== current) return
    current.backend = createBrowserBackend(browserModel, tokenModel, codec)
    update({ model: { status: "ready" } })
  } catch (e) {
    if (session !== current) return
    console.warn("Failed to load the tokenizer", e)
    update({ model: { status: "error", message: getErrorMessage(e) } })
  } finally {
    current.loading = undefined
  }
}

const SCENE_MODEL = getBrowserModel("LFM3-1.7B")!

// shows the computed layers in the scene, also during an answer
export function setSceneTap(tap?: TokenModelTap) {
  sceneTap = tap
  if (session?.usesSceneModel) session.tokenModel?.setTap(tap)
}

// for this and the next sessions, the conversation continues
export async function selectModel(name: string) {
  if (!session) return // the chat was closed in the meantime
  if (session.usesSceneModel)
    return getChat().notify("the split view has only the model of the scene")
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
  if (!current || current.backend || current.loading || current.usesSceneModel) return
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

const createBrowserBackend = (
  { key, name, contextLength }: BrowserModel,
  tokenModel: TfjsTokenModel,
  codec: TokenCodec,
) => new BrowserBackend(tokenModel, codec, { name, format: FORMATS[key], contextLength })

async function loadBrowserBackend(
  browserModel: BrowserModel,
  signal: AbortSignal,
  onProgress: (loadedBytes: number, totalBytes: number) => void,
) {
  const modelDef = getModelDef(browserModel.key)!
  const codecPromise = loadCodec(fetchTokenizer(modelDef, signal))
  codecPromise.catch(() => {}) // handled below, if the model doesn't fail first
  const model = await loadPretrained(modelDef, { signal, onProgress })
  const tokenModel = new TfjsTokenModel(model)
  try {
    const codec = await codecPromise
    return { tokenModel, backend: createBrowserBackend(browserModel, tokenModel, codec) }
  } catch (e) {
    tokenModel.dispose()
    throw e
  }
}

export function closeSession() {
  session?.loading?.abort()
  session?.running?.abort()
  session?.tokenModel?.dispose({ keepModel: session.usesSceneModel })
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
