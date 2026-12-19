import * as tf from "@tensorflow/tfjs"
import { Lfm2Backend } from "@/agent/backends/lfm2"
import { loadLfm2Codec } from "@/agent/backends/lfm2-codec"
import { TfjsTokenModel } from "@/agent/backends/tfjs"
import { runAgent } from "@/agent/loop"
import { builtInTools } from "@/agent/tools"
import { createTurn, reduceTurn } from "@/agent/turn"
import { loadPretrained } from "@/model/load-pretrained"
import { isModelCached } from "@/model/model-cache"
import { getModelDef } from "@/model/models"
import { useGlobalStore } from "@/store"
import type { Message } from "@/agent/types"

// The model of the chat, loaded while /chat is open, and its generations. The conversation is in the store

export const MODEL_NAME = "LFM2.5-350M"
export const DOWNLOAD_SIZE = "709 MB"
export const CONTEXT_LENGTH = 2048 // checked up to this length, see ml-notebooks/lfm2_tools.py

interface Session {
  loading?: AbortController
  running?: AbortController
  tokenModel?: TfjsTokenModel
  backend?: Lfm2Backend
}

let session: Session | undefined

const getChat = () => useGlobalStore.getState().chat
const getChatModelDef = () => getModelDef("lfm2.5-350m")!

// loads the model, if it doesn't have to be downloaded first
export async function openSession() {
  const { update } = getChat()
  const current: Session = {}
  session = current
  if (tf.getBackend() !== "webgpu") return update({ model: { status: "unsupported" } })
  const isCached = await isModelCached(getChatModelDef())
  if (session !== current) return
  if (isCached) await loadModel()
  else update({ model: { status: "confirm" } })
}

export async function loadModel() {
  const current = session
  if (!current || current.backend || current.loading) return
  const { update } = getChat()
  const loading = new AbortController()
  current.loading = loading
  update({ model: { status: "loading" } })
  try {
    const [model, codec] = await Promise.all([
      loadPretrained(getChatModelDef(), {
        signal: loading.signal,
        onProgress: (loadedBytes, totalBytes) => {
          if (!loading.signal.aborted) {
            update({ model: { status: "loading", loadedBytes, totalBytes } })
          }
        },
      }),
      loadLfm2Codec(),
    ])
    const tokenModel = new TfjsTokenModel(model)
    if (loading.signal.aborted) return tokenModel.dispose()
    current.tokenModel = tokenModel
    const options = { name: MODEL_NAME, contextLength: CONTEXT_LENGTH }
    current.backend = new Lfm2Backend(tokenModel, codec, options)
    update({ model: { status: "ready" } })
  } catch (e) {
    if (loading.signal.aborted) return
    console.warn("Failed to load the chat model", e)
    update({ model: { status: "error", message: e instanceof Error ? e.message : String(e) } })
  } finally {
    if (current.loading === loading) current.loading = undefined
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

export const getActiveTools = (disabledTools: string[]) =>
  builtInTools.filter((t) => !disabledTools.includes(t.name))

export async function sendMessage(text: string) {
  const { backend, running } = session ?? {}
  if (!session || !backend || running) return
  const { addMessage, addTurn, updateTurn, update } = getChat()
  const controller = new AbortController()
  const current = session
  current.running = controller
  update({ isRunning: true })
  addMessage({ role: "user", content: text })
  const id = addTurn(createTurn(text))
  try {
    const { messages, systemPrompt, disabledTools, options } = getChat()
    const system: Message[] = systemPrompt ? [{ role: "system", content: systemPrompt }] : []
    const events = runAgent(backend, {
      messages: [...system, ...messages],
      tools: getActiveTools(disabledTools),
      options,
      signal: controller.signal,
    })
    for await (const event of events) {
      updateTurn(id, (turn) => reduceTurn(turn, event))
      if (event.type === "toolResult") addMessage(event.message)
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
