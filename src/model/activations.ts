import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import * as tf from "@tensorflow/tfjs"
import { useThree } from "@react-three/fiber"
import { useSample, type Sample } from "@/data"
import { useSceneStore, isDebug } from "@/store"
import { type ActivationStats, useActivationStats } from "./activation-stats"
import { createActivationSource, type ActivationSource } from "./activation-source"
import { useBackend } from "@/utils/webgpu"
import { createLatestOnly } from "@/utils/latest-only"
import { getSeqPosition } from "@/data/next-token"
import { imageInputRanges } from "@/data/preprocess"
import { getTokenInputColors, normalizeForLayer, type TokenInput } from "./normalize-layer"
import { hasGPUBuffers, uploadActivations } from "./upload-activations"
import { freeUnusedGpuBuffers, MAX_UNUSED_BYTES } from "./free-gpu-buffers"
import { hasPlaceholders } from "./packed/placeholder"
import type Backend from "three/src/renderers/common/Backend.js"
import type { NeuronLayer } from "@/neuron-layers"
import type { LayerActivations } from "./types"

interface UpdatedLayers {
  key: string // sample index and adapter version (LoRA: same model, new outputs)
  lids: Set<NeuronLayer["lid"]>
}

interface ActivationUpdaterProps {
  layers: NeuronLayer[]
  isPaused?: boolean // something else writes the activations, see ChatActivations
}

export function ActivationUpdater({ layers, isPaused = false }: ActivationUpdaterProps) {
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
  const updatedLayers = useRef<UpdatedLayers>(undefined)
  const latestSampleIdx = useRef<Sample["index"]>(-1)
  const source = useMemo(() => {
    const isNextToken = ds?.task === "nextToken"
    if (!model || isPaused) return
    return createActivationSource({ model, layers, backend, isNextToken })
  }, [model, ds, layers, backend, isPaused])
  useEffect(() => () => source?.dispose(), [source])

  const maybeUpdate = useCallback(
    async (sample?: Sample, focusIdx?: number) => {
      if (!model || !source || !sample || hasPlaceholders(model)) return
      latestSampleIdx.current = sample.index
      const key = `${sample.index}_${adapterVersion}`
      const updated = updatedLayers.current?.key === key ? updatedLayers.current.lids : undefined
      const isNextToken = ds?.task === "nextToken"
      const layersToUpdate = getLayersToUpdate(layers, { updated, focusIdx, isNextToken })
      if (!layersToUpdate.length) return

      const seqPos = isNextToken ? getSeqPosition(sample.X, ds.tokenizer) : undefined
      const tokenInput = ds?.tokenizer ? { tokenizer: ds.tokenizer, task: ds.task } : undefined
      const inputRange = ds?.preprocessFunc && imageInputRanges[ds.preprocessFunc]
      const isStale = () => latestSampleIdx.current !== sample.index // model changed (see reset below)

      const t0 = performance.now()
      const newActivations = await getActivations(backend, model, layersToUpdate, sample, {
        source,
        isRegression,
        stats,
        seqPos,
        tokenInput,
        inputRange,
        shouldAbort: isStale,
      })
      if (!newActivations) return // aborted
      setActivations(newActivations)
      invalidate()
      freeUnusedGpuBuffers(MAX_UNUSED_BYTES)
      const dt = performance.now() - t0
      if (isDebug()) console.log(`>> total: ${dt}ms (${layersToUpdate.length})`)

      const newlyUpdated = source.updatesAllLayers ? layers : layersToUpdate
      const lids = new Set([...(updated ?? []), ...newlyUpdated.map((l) => l.lid)])
      updatedLayers.current = { key, lids }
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
      source,
    ],
  )

  // start over when the model changes
  useEffect(() => {
    return () => {
      updatedLayers.current = undefined
      latestSampleIdx.current = -1
      source?.reset() // e.g. new LoRA adapter: same model, new outputs
    }
    // oxlint-disable-next-line react/exhaustive-effect-dependencies -- maybeUpdate changes with the model
  }, [maybeUpdate, source])

  // at most one update at a time: otherwise fast input (typing, autocomplete) queues up forward passes that block the
  // main thread and compete with rendering on the GPU
  const [requestUpdate] = useState(() =>
    createLatestOnly((e) => console.error("Error updating activations", e)),
  )
  useEffect(() => {
    if (!hasRendered) return // make sure scene has rendered at least once for activation buffer binding
    requestUpdate(() => maybeUpdate(currSample, currFocusIdx))
  }, [currSample, currFocusIdx, requestUpdate, maybeUpdate, hasRendered])

  return null
}

interface LayersToUpdateOptions {
  updated?: Set<NeuronLayer["lid"]> // already show the current sample
  focusIdx?: number // only this layer is shown (flat view)
  isNextToken?: boolean
}

export function getLayersToUpdate(
  layers: NeuronLayer[],
  { updated, focusIdx, isNextToken }: LayersToUpdateOptions,
) {
  // nextToken: the next word suggestions (TextArea) need the output layer even if another layer is focussed
  const isNeeded = (l: NeuronLayer) =>
    focusIdx === undefined || l.index === focusIdx || (!!isNextToken && l.layerPos === "output")
  return layers.filter((l) => isNeeded(l) && !updated?.has(l.lid))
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
  source: ActivationSource
  isRegression?: boolean
  stats?: { [layerIdx: number]: ActivationStats | undefined }
  seqPos?: number // nextToken: show only the output at this position
  tokenInput?: TokenInput // input layer colors for tokenizer datasets, see getTokenInputColors
  inputRange?: [number, number] // value range of preprocessed images, see imageInputRanges
  shouldAbort?: () => boolean
}

export async function getActivations(
  backend: Backend,
  model: tf.LayersModel,
  requestedLayers: NeuronLayer[],
  sample: Sample,
  {
    source,
    isRegression,
    stats,
    seqPos,
    tokenInput,
    inputRange,
    shouldAbort,
  }: GetActivationsOptions,
) {
  await tf.ready()
  const computed = await source.compute(sample, requestedLayers, { seqPos, shouldAbort })
  if (!computed) return // aborted

  // make sure layer component has mounted and buffer is attached (skipped if already, e.g. autocomplete: ~3ms)
  const layers = computed.map(({ layer }) => layer)
  if (!hasGPUBuffers(backend, layers)) await new Promise((r) => setTimeout(r, 0))

  const numPositions = tokenInput && getSeqPosition(sample.X, tokenInput.tokenizer) + 1
  const newLayerActivations: { [layerIdx: number]: LayerActivations } = {}
  try {
    const start = performance.now()
    for (const { layer, tensor: actTensor } of computed) {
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
        const data = await uploadActivations({ backend, normalized, layer })
        // textures are updated in layer-textured.tsx
        if (data) newLayerActivations[layer.index] = { normalizedActivations: data }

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
    computed.forEach(({ tensor }) => tensor.dispose())
  }
}
