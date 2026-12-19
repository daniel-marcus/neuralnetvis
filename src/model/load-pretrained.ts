import * as tf from "@tensorflow/tfjs"
import { isDebug } from "@/store"
import { getWeightsFromSafetensors } from "./safetensors"
import { getCachedFetch, removeOldVersions } from "./model-cache"
import "./layers" // registers the custom layers
import type { ModelDef } from "./models"

interface LoadOptions {
  signal?: AbortSignal // cancels the download
  onProgress?: (loadedBytes: number, totalBytes: number) => void
  onInit?: () => void // downloaded, the model is built next
}

// pretrained model with weights (from the cache if already downloaded)
export async function loadPretrained(
  modelDef: ModelDef,
  { signal, onProgress, onInit }: LoadOptions = {},
) {
  const { path, version, safetensors } = modelDef
  const time = getTimer()
  // download first (with progress), then build the model: tfjs creates all variables with random
  // initial values before assigning the weights, see loadLayersModelFromIOHandler
  const fetchFunc = await getCachedFetch(version, onProgress, signal)
  let artifacts: tf.io.ModelArtifacts | undefined
  if (safetensors) {
    const modelJson = (await (await fetchFunc(path)).json()) as tf.io.ModelJSON
    const weightsBuffer = await (await fetchFunc(safetensors.url)).arrayBuffer()
    time("download")
    signal?.throwIfAborted() // e.g. from the cache
    onInit?.()
    const weightSpecs = modelJson.weightsManifest.flatMap((group) => group.weights)
    const weightData = getWeightsFromSafetensors(weightsBuffer, weightSpecs, safetensors.mapper)
    artifacts = { modelTopology: modelJson.modelTopology, weightSpecs, weightData }
    time("mapping")
  } else {
    artifacts = await tf.io.http(path, { fetchFunc }).load?.()
    if (!artifacts) throw new Error("No model artifacts")
    time("download")
    signal?.throwIfAborted()
    onInit?.()
  }
  const model = await tf.loadLayersModel(tf.io.fromMemory(artifacts))
  time("init")
  removeOldVersions(modelDef)
  return model
}

function getTimer() {
  let last = performance.now()
  return (step: string) => {
    const now = performance.now()
    if (isDebug()) console.log(`model ${step}: ${Math.round(now - last)}ms`)
    last = now
  }
}
