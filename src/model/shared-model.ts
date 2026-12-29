import { freeAllUnusedGpuBuffers } from "./free-gpu-buffers"
import { loadPretrained, type LoadOptions } from "./load-pretrained"
import type * as tf from "@tensorflow/tfjs"
import type { ModelDef } from "./models"

// Models with isShared are only once in memory: the scene and the chat borrow the same one. It's disposed as soon as
// nobody uses it, except while it's kept: between two views, the first one has already given it back

interface SharedModel {
  users: number // incl. the ones that wait for it
  loading: Promise<tf.LayersModel>
  controller: AbortController
  listeners: Set<LoadOptions>
  progress?: [loadedBytes: number, totalBytes: number]
  isInit?: boolean // downloaded
  model?: tf.LayersModel
}

const sharedModels = new Map<string, SharedModel>()
let keptKey: string | undefined

export const hasSharedModel = ({ key }: ModelDef) => sharedModels.has(key)

// The model has to be given back with returnModel. signal: the download continues if somebody else waits for it
export async function borrowModel(
  modelDef: ModelDef,
  options: LoadOptions = {},
  load = loadPretrained,
) {
  if (!modelDef.isShared) return load(modelDef, options)
  const { signal } = options
  signal?.throwIfAborted()
  const { key } = modelDef
  const shared = sharedModels.get(key) ?? startLoading(modelDef, load)
  shared.users++
  if (!shared.model) {
    if (shared.progress) options.onProgress?.(...shared.progress)
    if (shared.isInit) options.onInit?.()
    shared.listeners.add(options)
  }
  let onAbort: (() => void) | undefined
  const aborted = new Promise<never>((_, reject) => {
    onAbort = () => reject(signal!.reason)
    signal?.addEventListener("abort", onAbort)
  })
  try {
    return await Promise.race([shared.loading, aborted])
  } catch (e) {
    release(key, shared)
    throw e
  } finally {
    shared.listeners.delete(options)
    signal?.removeEventListener("abort", onAbort!)
  }
}

function startLoading(modelDef: ModelDef, load: typeof loadPretrained) {
  const { key } = modelDef
  const controller = new AbortController()
  const listeners = new Set<LoadOptions>()
  const loading = load(modelDef, {
    signal: controller.signal,
    onProgress: (...progress) => {
      shared.progress = progress
      for (const l of listeners) l.onProgress?.(...progress)
    },
    onInit: () => {
      shared.isInit = true
      for (const l of listeners) l.onInit?.()
    },
  })
  const shared: SharedModel = { users: 0, loading, controller, listeners }
  sharedModels.set(key, shared)
  loading.then(
    (model) => {
      shared.model = model
      if (controller.signal.aborted) dispose(model) // too late to cancel it
    },
    () => {
      if (sharedModels.get(key) === shared) sharedModels.delete(key) // can be tried again
    },
  )
  return shared
}

function release(key: string, shared: SharedModel) {
  shared.users--
  disposeUnused(key, shared)
}

function disposeUnused(key: string, shared: SharedModel) {
  if (shared.users > 0 || (shared.model && key === keptKey)) return
  if (sharedModels.get(key) !== shared) return // failed or already disposed
  sharedModels.delete(key)
  if (shared.model) dispose(shared.model)
  else shared.controller.abort()
}

function dispose(model: tf.LayersModel) {
  model.dispose()
  freeAllUnusedGpuBuffers()
}

// disposes the model, if nobody else uses it. false: not a shared one, the caller has to dispose it
export function returnSharedModel(model: tf.LayersModel) {
  for (const [key, shared] of sharedModels) {
    if (shared.model !== model) continue
    release(key, shared)
    return true
  }
  return false
}

export function returnModel(model: tf.LayersModel) {
  if (!returnSharedModel(model)) dispose(model)
}

// This model stays in memory without users, as soon as it's loaded. Only one: the previous one is not kept anymore
export function keepSharedModel(key?: string) {
  keptKey = key
  for (const [k, shared] of sharedModels) disposeUnused(k, shared)
}
