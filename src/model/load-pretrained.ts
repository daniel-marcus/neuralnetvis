import * as tf from "@tensorflow/tfjs"
import { isDebug } from "@/store"
import { freeAllUnusedGpuBuffers } from "./free-gpu-buffers"
import { assertFitsGpu, canUsePackedWeights, makePackedTensor } from "./packed/packed"
import { withPlaceholders } from "./packed/placeholder"
import { getQuantizedWeights, getWeightsFromSafetensors, isQuantizedWeight } from "./safetensors"
import { getCachedFetch, removeOldVersions } from "./model-cache"
import "./layers" // registers the custom layers
import type { ModelDef } from "./models"
import type { SafetensorsMapperName } from "./safetensors"

export interface LoadOptions {
  signal?: AbortSignal // cancels the download
  onProgress?: (loadedBytes: number, totalBytes: number) => void
  onInit?: () => void // downloaded, the model is built next
}

// false: the weights would need too much memory without WebGPU
export const isModelSupported = ({ safetensors }: ModelDef) =>
  !safetensors?.needsWebGPU || canUsePackedWeights()

// pretrained model with weights (from the cache if already downloaded)
export async function loadPretrained(
  modelDef: ModelDef,
  { signal, onProgress, onInit }: LoadOptions = {},
) {
  const { path, version, safetensors } = modelDef
  if (!isModelSupported(modelDef)) {
    throw new Error(`${modelDef.name ?? modelDef.key} needs WebGPU`) // before the download
  }
  const time = getTimer()
  // download first (with progress), then build the model: tfjs creates all variables with random
  // initial values before assigning the weights, see loadLayersModelFromIOHandler
  const fetchFunc = await getCachedFetch(version, onProgress, signal)
  let artifacts: tf.io.ModelArtifacts | undefined
  if (safetensors) {
    const modelJson = (await (await fetchFunc(path)).json()) as tf.io.ModelJSON
    const weightSpecs = modelJson.weightsManifest.flatMap((group) => group.weights)
    const isPacked = !!safetensors.is4Bit && canUsePackedWeights()
    if (isPacked) assertFitsGpu(weightSpecs.map((spec) => spec.shape)) // before the download
    const weightsBuffer = await (await fetchFunc(safetensors.url)).arrayBuffer()
    time("download")
    signal?.throwIfAborted() // e.g. from the cache
    onInit?.()
    if (isPacked) {
      const model = await load4BitModel(modelJson, weightsBuffer, safetensors.mapper)
      time("init (4-bit)")
      removeOldVersions(modelDef)
      return model
    }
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

// The weights are assigned to the model's variables one by one: tfjs' weight loading (weightData) needs float32
async function load4BitModel(
  { modelTopology, weightsManifest }: tf.io.ModelJSON,
  buffer: ArrayBuffer,
  mapper: SafetensorsMapperName,
) {
  const topology = withPlaceholders(modelTopology)
  const model = await tf.loadLayersModel(tf.io.fromMemory({ modelTopology: topology }))
  const weights: Record<string, tf.Tensor> = {}
  try {
    const weightSpecs = weightsManifest.flatMap((group) => group.weights)
    for (const { spec, weight } of getQuantizedWeights(buffer, weightSpecs, mapper)) {
      weights[spec.name] = isQuantizedWeight(weight)
        ? makePackedTensor(weight, spec.shape)
        : tf.tensor(weight, spec.shape)
    }
    model.loadWeights(weights) // by name, all of them are required
    return model
  } catch (e) {
    model.dispose()
    throw e
  } finally {
    tf.dispose(weights) // the variables keep the data
    freeAllUnusedGpuBuffers()
  }
}

function getTimer() {
  let last = performance.now()
  return (step: string) => {
    const now = performance.now()
    if (isDebug()) console.log(`model ${step}: ${Math.round(now - last)}ms`)
    last = now
  }
}
