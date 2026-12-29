import * as tf from "@tensorflow/tfjs"
import { BrowserBackend } from "@/agent/backends/browser"
import { loadCodec, type TokenCodec } from "@/agent/backends/codec"
import { gpt2Format, tinyStoriesFormat } from "@/agent/backends/completion-format"
import { lfm2Format } from "@/agent/backends/lfm2-template"
import { lfm3Format } from "@/agent/backends/lfm3-template"
import { loadOllamaBackend } from "@/agent/backends/ollama"
import { TfjsTokenModel, type TokenModelTap } from "@/agent/backends/tfjs"
import { attachFiles, findMentions } from "@/agent/attachments"
import { files } from "@/agent/files"
import { runAgent } from "@/agent/loop"
import { onQuestion } from "@/agent/questions"
import { createTurn, reduceTurn } from "@/agent/turn"
import { fetchTokenizer, isModelCached } from "@/model/model-cache"
import { getModelDef } from "@/model/models"
import { borrowModel, hasSharedModel, returnModel } from "@/model/shared-model"
import { getScene, useGlobalStore } from "@/store"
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

// The model of the chat, loaded while the chat is open (/chat or next to the scene), and its generations. The
// conversation is in the store

const STORAGE_KEY = "chat-model"
const OLLAMA_STORAGE_KEY = "chat-ollama"

onQuestion(showQuestion)

interface Session {
  modelName: string
  loading?: AbortController
  running?: AbortController
  replaying?: AbortController
  model?: tf.LayersModel // borrowed, see closeSession
  tokenModel?: TfjsTokenModel
  backend?: ChatBackend
}

let splitModel: BrowserModel | undefined // of the split view, if it's open
let sceneTap: { model: tf.LayersModel; tap: TokenModelTap } | undefined
let session: Session | undefined

const getChat = () => useGlobalStore.getState().chat

const FORMATS: Record<BrowserModelKey, ChatFormat> = {
  "lfm2.5-350m": lfm2Format,
  "lfm3-1.7b": lfm3Format,
  gpt2: gpt2Format,
  tinystories: tinyStoriesFormat,
}

// Loads the model, if it doesn't have to be downloaded first. sceneModel: next to its scene, with the same model.
// An open session with this model continues, also during an answer
export async function openSession(sceneModel?: BrowserModel) {
  splitModel = sceneModel
  const modelName = sceneModel?.name ?? readSelectedModel()
  if (session?.modelName === modelName) return
  closeSession()
  const { update, note, items, modelName: prevName } = getChat()
  if (items.length && modelName !== prevName) note("model", `model: ${modelName}`)
  const current: Session = { modelName }
  session = current
  const browserModel = getBrowserModel(modelName)
  update({ modelName, contextLength: browserModel?.contextLength })
  if (!browserModel || readStorage(OLLAMA_STORAGE_KEY)) enableOllama()
  if (!browserModel) return loadModel()
  if (tf.getBackend() !== "webgpu") return update({ model: { status: "unsupported" } })
  const modelDef = getModelDef(browserModel.key)!
  const isCached = hasSharedModel(modelDef) || (await isModelCached(modelDef))
  if (session !== current) return
  if (isCached) await loadModel()
  else update({ model: { status: "confirm" } })
}

// shows the computed layers in the scene, also during an answer
export function setSceneTap(model: tf.LayersModel, tap?: TokenModelTap) {
  if (!tap && sceneTap?.model !== model) return // another scene has already replaced it
  sceneTap = tap && { model, tap }
  updateTap()
}

function updateTap() {
  const isSame = !!session?.model && session.model === sceneTap?.model
  session?.tokenModel?.setTap(isSame ? sceneTap?.tap : undefined)
  if (isSame) void showConversation()
}

// ~4 s for 2300 tokens, longer conversations are not worth the wait
const MAX_REPLAYED_TOKENS = 4096

// A new scene is empty: computes the conversation again, during an answer it's filled with the next tokens
async function showConversation() {
  if (!session?.tokenModel || session.running) return
  session.replaying?.abort()
  const controller = new AbortController()
  session.replaying = controller
  try {
    await session.tokenModel.replay(controller.signal, MAX_REPLAYED_TOKENS)
  } catch (e) {
    if (!controller.signal.aborted) console.warn("Failed to show the conversation in the scene", e)
  }
}

// after the conversation was cleared, not during an answer: the scene is empty, too
export function resetSession() {
  session?.replaying?.abort()
  session?.tokenModel?.reset()
}

// for this and the next sessions, the conversation continues
export async function selectModel(name: string) {
  if (!session) return // the chat was closed in the meantime
  if (splitModel) return getChat().notify("the split view has only the model of the scene")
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
  const { modelName } = current
  const { update, model: prevState } = getChat()
  const loading = new AbortController()
  current.loading = loading
  update({ model: { status: "loading" } })
  if (splitModel && (prevState.status === "confirm" || prevState.status === "error")) loadScene()
  try {
    const browserModel = getBrowserModel(modelName)
    if (!browserModel) {
      const backend = await loadOllamaBackend(modelName, loading.signal)
      if (loading.signal.aborted) return
      current.backend = backend
      update({ model: { status: "ready" }, contextLength: backend.contextLength })
      return
    }
    const loaded = await loadBrowserBackend(
      browserModel,
      loading.signal,
      (loadedBytes, totalBytes) => {
        if (!loading.signal.aborted) {
          update({ model: { status: "loading", loadedBytes, totalBytes } })
        }
      },
    )
    if (loading.signal.aborted) return disposeModel(loaded)
    Object.assign(current, loaded)
    if (splitModel) selectedModel = modelName // also for /chat, until the page is reloaded
    updateTap()
    update({ model: { status: "ready" } })
  } catch (e) {
    if (loading.signal.aborted) return
    console.warn("Failed to load the chat model", e)
    update({ model: { status: "error", message: getErrorMessage(e) } })
  } finally {
    if (current.loading === loading) current.loading = undefined
  }
}

// the user has confirmed the download, the scene shares it
function loadScene() {
  const { modelLoadState, setLoadWeights } = getScene().getState()
  if (modelLoadState !== "full") setLoadWeights(true)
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
  const model = await borrowModel(modelDef, { signal, onProgress })
  const tokenModel = new TfjsTokenModel(model)
  try {
    const codec = await codecPromise
    return { model, tokenModel, backend: createBrowserBackend(browserModel, tokenModel, codec) }
  } catch (e) {
    disposeModel({ model, tokenModel })
    throw e
  }
}

function disposeModel({ model, tokenModel }: Pick<Session, "model" | "tokenModel">) {
  tokenModel?.dispose({ keepModel: true })
  if (model) returnModel(model)
}

export function closeSession() {
  if (!session) return
  session.loading?.abort()
  session.running?.abort()
  session.replaying?.abort()
  disposeModel(session)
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
  current.replaying?.abort()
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
