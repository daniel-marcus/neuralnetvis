import { useCallback, useEffect, useMemo, useRef } from "react"
import * as tf from "@tensorflow/tfjs"
import { useThree } from "@react-three/fiber"
import { useSample, type Sample } from "@/data"
import { useSceneStore, isDebug } from "@/store"
import { type ActivationStats, useActivationStats } from "./activation-stats"
import { getLayerActivationsAsync, getSingleOutput } from "./get-layer-activations"
import { isWebGPUBackend, useBackend } from "@/utils/webgpu"
import { normalize, normalizeSequence, scaleNormalize } from "@/data/utils"
import { getSeqPosition } from "@/data/next-token"
import { imageInputRanges } from "@/data/preprocess"
import { getTokenAttribution } from "./token-attribution"
import { IncrementalActivations } from "./incremental-activations"
import { SceneActivations } from "./scene-activations"
import { freeUnusedGpuBuffers, MAX_UNUSED_BYTES } from "./free-gpu-buffers"
import { hasPlaceholders } from "./packed/placeholder"
import { getLayerValues } from "@/neuron-layers/layers"
import type Backend from "three/src/renderers/common/Backend.js"
import type { NeuronLayer } from "@/neuron-layers"
import type { LayerActivations } from "./types"
import type { TokenizerType } from "@/data/tokenizer"
import type { Dataset } from "@/data/types"
import type { UserData } from "@/scene-views/3d-model/layer-instanced"

// key: sample index and adapter version (LoRA: same model, new outputs)
type UpdateTracker = Map<string, Set<NeuronLayer["lid"]>>

export function ActivationUpdater({ layers }: { layers: NeuronLayer[] }) {
  const currSample = useSample()
  const model = useSceneStore((s) => s.model)
  const stats = useActivationStats()
  const setActivations = useSceneStore((s) => s.setActivations)
  const currFocusIdx = useFlatViewFocussed()
  const invalidate = useThree((s) => s.invalidate)
  const backend = useBackend()
  const hasRendered = useSceneStore((s) => s.hasRendered)
  const isRegression = useSceneStore((s) => s.isRegression())
  const ds = useSceneStore((s) => s.ds)
  const adapterVersion = useSceneStore((s) => s.adapterVersion)

  // keep track which layers already show the current sample
  const updateTracker = useRef<UpdateTracker>(new Map())
  const latestSampleIdx = useRef<Sample["index"]>(-1)
  // nextToken: only the new positions of a growing text, undefined: full forward passes
  const incremental = useMemo(
    () =>
      model && ds?.task === "nextToken" ? createIncremental(model, layers, backend) : undefined,
    [model, ds, layers, backend],
  )
  useEffect(() => () => incremental?.dispose(), [incremental])

  const maybeUpdate = useCallback(
    async (sample?: Sample, focusIdx?: number) => {
      if (!model || !sample || hasPlaceholders(model)) return
      latestSampleIdx.current = sample.index
      const trackerKey = `${sample.index}_${adapterVersion}`

      const updatedLayers = updateTracker.current.get(trackerKey) ?? new Set()
      const needsUpdate = (l: NeuronLayer) => !updatedLayers.has(l.lid)
      // nextToken: the next word suggestions (TextArea) need the output layer even if another layer is focussed
      const keepOutput = ds?.task === "nextToken"
      const isFocussed = (l: NeuronLayer) =>
        l.index === focusIdx || (keepOutput && l.layerPos === "output")
      const layersToUpdate =
        typeof focusIdx === "number"
          ? layers.filter((l) => isFocussed(l) && needsUpdate(l))
          : layers.filter(needsUpdate)
      // all hidden layers are updated together
      const updatesAll = incremental instanceof SceneActivations

      if (!layersToUpdate.length) return

      const seqPos = ds?.task === "nextToken" ? getSeqPosition(sample.X, ds.tokenizer) : undefined
      const tokenInput = ds?.tokenizer ? { tokenizer: ds.tokenizer, task: ds.task } : undefined
      const inputRange = ds?.preprocessFunc && imageInputRanges[ds.preprocessFunc]
      const isStale = () => latestSampleIdx.current !== sample.index // model changed (see reset below)

      const t0 = performance.now()
      // let lastYield = t0

      const LAYERS_PER_BATCH = 500 // TODO: tune for large models
      for (let i = 0; i < layersToUpdate.length; i += LAYERS_PER_BATCH) {
        if (latestSampleIdx.current !== sample.index) return // abort if sample changed already
        const layersBatch = layersToUpdate.slice(i, i + LAYERS_PER_BATCH)
        const newActivations = await getActivations(backend, model, layersBatch, sample, {
          isRegression,
          stats,
          seqPos,
          tokenInput,
          inputRange,
          shouldAbort: isStale,
          incremental,
        })
        if (!newActivations) return // aborted
        setActivations(newActivations)
        invalidate()
        freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
        // await new Promise((r) => setTimeout(r, 0)) // yield to avoid blocking
      }
      const dt = performance.now() - t0
      if (isDebug()) console.log(`>> total: ${dt}ms (${layersToUpdate.length})`)

      const newUpdated = new Set(updatedLayers)
      const updated = updatesAll ? layers : layersToUpdate
      updated.forEach((l) => newUpdated.add(l.lid))
      updateTracker.current = new Map()
      updateTracker.current.set(trackerKey, newUpdated)
    },
    [
      backend,
      model,
      layers,
      invalidate,
      setActivations,
      isRegression,
      stats,
      ds,
      adapterVersion,
      incremental,
    ],
  )

  // reset update tracker when model changes
  useEffect(() => {
    return () => {
      updateTracker.current.clear()
      latestSampleIdx.current = -1
      incremental?.reset() // e.g. new LoRA adapter: same model, new outputs
    }
  }, [maybeUpdate, incremental])

  // At most one update at a time: requests in the meantime replace each other, only the latest one runs
  // afterwards. Otherwise fast input (typing, autocomplete) queues up forward passes that block the
  // main thread and compete with rendering on the GPU.
  const queue = useRef<{ isRunning: boolean; next?: () => Promise<void> }>({ isRunning: false })
  const requestUpdate = useCallback(
    async (sample?: Sample, focusIdx?: number) => {
      const q = queue.current
      q.next = () => maybeUpdate(sample, focusIdx) // with the current model
      if (q.isRunning) return
      q.isRunning = true
      try {
        while (q.next) {
          const update = q.next
          q.next = undefined
          await update().catch((e) => console.error("Error updating activations", e))
        }
      } finally {
        q.isRunning = false
      }
    },
    [maybeUpdate],
  )

  useEffect(() => {
    if (!hasRendered) return // make sure scene has rendered at least once for activation buffer binding
    requestUpdate(currSample, currFocusIdx)
  }, [currSample, currFocusIdx, requestUpdate, hasRendered])

  return null
}

function useFlatViewFocussed() {
  // avoid updates during scrolling when focusIdx changes often
  const focusIdx = useSceneStore((s) => s.focussedLayerIdx)
  const isFlatView = useSceneStore((s) => s.vis.flatView)
  return isFlatView ? focusIdx : undefined
}

export function useLayerActivations(layerIdx: number) {
  return useSceneStore((s) => s.activations[layerIdx])
}

export function useActivation(layerIdx: number, neuronIdx: number) {
  return useSceneStore((s) => s.activations[layerIdx]?.activations?.[neuronIdx])
}

interface GetActivationsOptions {
  isRegression?: boolean
  stats?: { [layerIdx: number]: ActivationStats | undefined }
  seqPos?: number // nextToken: show only the output at this position
  tokenInput?: TokenInput // input layer colors for tokenizer datasets, see getTokenInputColors
  inputRange?: [number, number] // value range of preprocessed images, see imageInputRanges
  shouldAbort?: () => boolean
  incremental?: Incremental // nextToken: only the new positions
}

export async function getActivations(
  backend: Backend,
  model: tf.LayersModel,
  requestedLayers: NeuronLayer[],
  sample: Sample,
  {
    isRegression,
    stats,
    seqPos,
    tokenInput,
    inputRange,
    shouldAbort,
    incremental,
  }: GetActivationsOptions,
) {
  const tfBackend = tf.getBackend()
  await tf.ready()
  const isIncremental = !!incremental && typeof seqPos === "number"
  const tokens = isIncremental ? Array.from(sample.X.slice(0, seqPos + 1)) : []
  // SceneActivations: writes the hidden layers into the scene's buffers, here only the output layer is left
  const isInScene = isIncremental && incremental instanceof SceneActivations
  const sceneOutput = isInScene ? await incremental.update(tokens, shouldAbort) : undefined
  if (isInScene && !sceneOutput) return
  const layers = isInScene
    ? requestedLayers.filter((l) => l.layerPos === "output")
    : requestedLayers
  if (!layers.length) sceneOutput?.dispose()
  const outputs = layers.map(({ tfLayer }) => getSingleOutput(tfLayer))
  // nextToken: only the new positions. Otherwise a full forward pass that yields to the main thread (rendering,
  // input), see getLayerActivationsAsync
  const tensors = sceneOutput
    ? layers.map(() => sceneOutput)
    : incremental instanceof IncrementalActivations && isIncremental
      ? incremental.update(tokens, outputs)
      : await getLayerActivationsAsync(model, sample.xTensor, outputs, { shouldAbort })
  if (!tensors) return
  const outputPos = isIncremental ? 0 : seqPos // incremental: the output is computed only at seqPos
  const activationTensors = tf.tidy(() =>
    tensors.map((t, i) =>
      typeof outputPos === "number" && layers[i].layerPos === "output"
        ? t.slice([0, outputPos, 0], [1, 1, -1]).reshape([1, -1]) // [1, seqLen, vocab] -> [1, vocab]
        : t,
    ),
  )
  tensors.forEach((t, i) => t !== activationTensors[i] && t.dispose()) // replaced by the slice

  // make sure layer component has mounted and buffer is attached (skipped if already, e.g. autocomplete: ~3ms)
  if (!hasGPUBuffers(backend, layers)) await new Promise((r) => setTimeout(r, 0))

  const numPositions = tokenInput && getSeqPosition(sample.X, tokenInput.tokenizer) + 1
  const newLayerActivations: { [layerIdx: number]: LayerActivations } = {}
  try {
    const start = performance.now()
    for (const [i, layer] of layers.entries()) {
      const actTensor = activationTensors?.[i] as tf.Tensor | undefined
      if (!actTensor) continue
      const layerStats = stats?.[layer.index]
      const normalized =
        tokenInput && layer.layerPos === "input"
          ? getTokenInputColors(model, sample, tokenInput)
          : normalizeForLayer({
              actTensor,
              layer,
              isRegression,
              layerStats,
              inputRange,
              numPositions,
            })
      try {
        // WebGPU: try to copy the buffer directly in GPU
        let gpuUpdateSuccess = tryWebGPUUpdate({ backend, tfBackend, normalized, layer })
        // fallback if WebGPU is not available or failed: WASM/WebGL via CPU
        if (!gpuUpdateSuccess) {
          const data = await fallbackCPUUpdate({ normalized, layer })
          // textures are updated in textured-layer.tsx
          newLayerActivations[layer.index] = { normalizedActivations: data }
        }

        if (layer.layerPos === "output") {
          // for output layers we still need to download the activations for output ranking & regression labels
          const activations = (await actTensor.data()) as Float32Array
          newLayerActivations[layer.index] = newLayerActivations[layer.index] ?? {}
          newLayerActivations[layer.index].activations = activations
        }
      } catch (e) {
        console.error("Error getting activations", e)
      } finally {
        normalized.dispose()
      }
    }

    const end = performance.now()
    if (isDebug()) console.log(`download/colors: ${end - start}ms`)
    return newLayerActivations
  } catch (e) {
    console.log("Error getting activations", e)
    return {}
  } finally {
    activationTensors?.forEach((t) => t?.dispose())
  }
}

type Incremental = IncrementalActivations | SceneActivations

function createIncremental(
  model: tf.LayersModel,
  layers: NeuronLayer[],
  backend: Backend,
): Incremental | undefined {
  try {
    if (isWebGPUBackend(backend) && tf.getBackend() === "webgpu")
      return new SceneActivations(model, layers, backend)
    return new IncrementalActivations(
      model,
      layers.map(({ tfLayer }) => getSingleOutput(tfLayer)),
    )
  } catch {
    return undefined // layers that mix positions, e.g. LSTM: full forward passes
  }
}

// WebGPU: buffers exist after the layers have been rendered
function hasGPUBuffers(backend: Backend, layers: NeuronLayer[]) {
  if (!isWebGPUBackend(backend)) return false
  return layers.every((l) => !!backend.get(l.page.attribute)?.buffer)
}

interface TokenInput {
  tokenizer: TokenizerType
  task?: Dataset["task"]
}

// token ids as colors don't mean anything: classification shows the impact of each token on the prediction,
// nextToken stays neutral (fill instead of zeros: created on the GPU, so the buffer can be copied directly)
function getTokenInputColors(
  model: tf.LayersModel,
  sample: Sample,
  { tokenizer, task }: TokenInput,
) {
  return task === "classification"
    ? getTokenAttribution(model, sample.xTensor, sample.X, tokenizer)
    : tf.fill(sample.xTensor.shape, 0)
}

interface NormalizeForLayerProps {
  actTensor: tf.Tensor<tf.Rank>
  layer: NeuronLayer
  isRegression?: boolean
  layerStats?: ActivationStats
  inputRange?: [number, number]
  numPositions?: number // token models: the text's positions (without padding), see normalizeSequence
}

export function normalizeForLayer({
  actTensor,
  layer,
  isRegression,
  layerStats,
  inputRange,
  numPositions,
}: NormalizeForLayerProps) {
  const isSoftmax = layer.tfLayer.getConfig().activation === "softmax"
  return tf.tidy(() => {
    // color input: back to [0, 1], as the preprocessed values can be negative (e.g. MobileNet: [-1, 1])
    const [min, max] = inputRange ?? [0, 1]
    const isShifted = layer.hasColorChannels && (min !== 0 || max !== 1)
    const source = isShifted ? actTensor.sub(min).div(max - min) : actTensor
    const tensor = layer.hasColorChannels
      ? source.transpose([0, 3, 1, 2]) // make channelIdx the first dimension to access separate color channels with offset ( [...allRed, ...allGreen, ...allBlue] )
      : source
    if (isRegression && layer.layerPos === "hidden" && layerStats) {
      const { mean, std } = layerStats
      const meanTensor = tf.tensor(mean)
      const stdTensor = tf.tensor(std)
      return scaleNormalize(tensor, meanTensor, stdTensor)
    } else if (isSoftmax) {
      return tensor
    } else if (numPositions && tensor.rank === 3) {
      return normalizeSequence(tensor, numPositions) // [B, seqLen, D]
    } else return normalize(tensor)
  })
}

interface TryWebGPUUpdateProps {
  backend: Backend
  tfBackend: string
  normalized: tf.Tensor<tf.Rank>
  layer: NeuronLayer
}
function tryWebGPUUpdate({ backend, tfBackend, normalized, layer }: TryWebGPUUpdateProps) {
  let success = false
  if (isWebGPUBackend(backend) && tfBackend === "webgpu") {
    let newGpuBuffer: GPUBuffer | undefined
    try {
      // @ts-expect-error type not compatible with tensor container
      newGpuBuffer = tf.tidy(() => normalized.dataToGPU().buffer) as GPUBuffer | undefined
    } catch {
      return false // data not on GPU (e.g. small tensors forwarded to CPU), use CPU fallback
    }
    const existingGpuBuffer = backend.get(layer.page.attribute)?.buffer
    if (newGpuBuffer && existingGpuBuffer) {
      if (isDebug()) console.log("copy GPU buffer")
      const commandEncoder = backend.device.createCommandEncoder()
      // buffer is shared with other layers: never write beyond this layer's slot
      const size = Math.min(newGpuBuffer.size, layer.numNeurons * 4)
      // args: from, sourceOffset, to, destinationOffset, size
      commandEncoder.copyBufferToBuffer(
        newGpuBuffer,
        0,
        existingGpuBuffer,
        layer.bufferOffset * 4,
        size,
      )

      const commands = commandEncoder.finish()
      backend.device.queue.submit([commands])
      success = true
    } else {
      console.warn("WebGPU buffer update: Coulnd't match buffers")
    }
  }
  return success
}

interface CPUUpdateProps {
  normalized: tf.Tensor<tf.Rank>
  layer: NeuronLayer
}

async function fallbackCPUUpdate({ normalized, layer }: CPUUpdateProps) {
  if (isDebug()) console.log("using fallback")
  const data = (await normalized.data()) as Float32Array
  getLayerValues(layer).set(data)
  // storage buffer updated via CPU (only this layer's range of the shared buffer)
  const { attribute } = layer.page
  attribute.addUpdateRange(layer.bufferOffset, data.length)
  attribute.needsUpdate = true
  for (const meshRef of layer.meshRefs) {
    const userData = meshRef.current?.userData as UserData | undefined
    if (!userData?.instancedActivations) continue
    userData.instancedActivations.needsUpdate = true // instanced buffer updated via CPU
  }
  return data
}
