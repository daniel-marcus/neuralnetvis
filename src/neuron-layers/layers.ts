import { useEffect, useMemo } from "react"
import type * as tf from "@tensorflow/tfjs"
import { isDebug, useSceneStore } from "@/store"
import { getMeshParams } from "./layout"
import { getUnits } from "./helpers"
import { ActivationsPage } from "./activations-page"
import { getLayerDef } from "@/model/layers"
import { getNodeIdx } from "@/model/get-layer-activations"
import type { InstancedMesh } from "three/webgpu"
import type { GroupRef, LayerPos, NeuronLayer, LayerType } from "./types"

const NO_LAYERS: NeuronLayer[] = []

// returns the layers of the model that can be shown (without invisible layers like Flatten)
// the layers are created once per model: which of them are mounted and shown is decided in Model
export function useLayers() {
  const model = useSceneStore((s) => s.model)
  const modelLoadState = useSceneStore((s) => s.modelLoadState)
  const task = useSceneStore((s) => s.ds?.task)
  const hasInputLabels = useSceneStore((s) => !!s.ds?.inputLabels?.length || !!s.ds?.tokenizer)
  const hasOutputLabels = useSceneStore((s) => !!s.ds?.outputLabels?.length)
  const setAllLayers = useSceneStore((s) => s.setAllLayers)

  const layers = useMemo(() => {
    if (!model) return NO_LAYERS
    const modelKey = `${model.name}_${modelLoadState}`
    return createLayers(model, modelKey, { task, hasInputLabels, hasOutputLabels })
  }, [model, modelLoadState, task, hasInputLabels, hasOutputLabels])

  useEffect(() => setAllLayers(layers), [layers, setAllLayers])
  useEffect(() => (model ? () => disposeBuffers(model) : undefined), [model])

  return layers
}

interface LayerOptions {
  task?: string
  hasInputLabels: boolean
  hasOutputLabels: boolean
}

function createLayers(model: tf.LayersModel, modelKey: string, options: LayerOptions) {
  const { task, hasInputLabels, hasOutputLabels } = options
  const { slots, scales } = getModelBuffers(model, modelKey, task)
  const tfLayers = [...model.layers.entries()].filter(([, tfLayer]) => isVisible(tfLayer))

  const layers: NeuronLayer[] = []
  const layersByTfLayer = new Map<tf.layers.Layer, NeuronLayer>()
  for (const [layerIndex, tfLayer] of tfLayers) {
    const className = tfLayer.getClassName() as LayerType
    const layerPos = getLayerPos(layerIndex, model)
    const inputLayers = getInputTfLayers(tfLayer)
      .map((l) => layersByTfLayer.get(l))
      .filter((l) => !!l)
    // fallback: inputs that are not layers of this model (e.g. from a nested model)
    const lastLayer = layers.at(-1)
    if (!inputLayers.length && lastLayer && hasInboundLayers(tfLayer)) inputLayers.push(lastLayer)
    const prevLayer = inputLayers.at(0)

    const { outputShape, units } = getLayerShape(tfLayer, layerPos, task)
    const meshParams =
      ["BatchNormalization", "RandomRotation", "Add", "Multiply"].includes(className) && !!prevLayer
        ? prevLayer.meshParams
        : getMeshParams(tfLayer, layerPos, units)
    // Dense on sequences: the units are applied to every position
    const { filters, units: unitsPerPosition } = tfLayer.getConfig()
    const numBiases = (filters as number) ?? (unitsPerPosition as number) ?? units

    const hasColorChannels = layerPos === "input" && outputShape[3] === 3
    const channels = hasColorChannels ? 3 : 1
    const meshRefs = Array.from({ length: channels }).map(createMeshRef)
    const groupRefs = Array.from({ length: channels }).map(createGroupRef)

    const { page, offset: bufferOffset } = slots.get(layerIndex)!

    const layer: NeuronLayer = {
      lid: `${modelKey}_${tfLayer.name}_${units}`,
      index: layerIndex,
      layerType: className,
      layerPos,
      tfLayer,
      outputShape,
      inputLayers,
      prevLayer,
      numNeurons: units,
      numBiases,
      meshRefs,
      groupRefs,
      meshParams,
      hasLabels:
        (layerPos === "input" && hasInputLabels) || (layerPos === "output" && hasOutputLabels),
      hasColorChannels,
      page,
      bufferOffset,
      scales,
    }
    layers.push(layer)
    layersByTfLayer.set(tfLayer, layer)
  }

  if (isDebug()) {
    const totalNeurons = layers.reduce((acc, l) => acc + l.numNeurons, 0)
    console.log({ model: model.name, totalNeurons })
  }
  return layers
}

// view on the values of a layer in its page: creates the page's JS array, not needed if the values are on the GPU
type LayerSlot = Pick<NeuronLayer, "page" | "bufferOffset" | "numNeurons">

export function getLayerValues({ page, bufferOffset, numNeurons }: LayerSlot) {
  return page.getValues().subarray(bufferOffset, bufferOffset + numNeurons)
}

// for color layers: only the values for the given channelIdx
// the layer's values have to be like: [...allRed, ...allGreen, ...allBlue], see activations.ts
export function getChannelValues(layer: LayerSlot, channelIdx: number, numChannels: number) {
  const channelUnits = layer.numNeurons / numChannels
  const offset = channelIdx * channelUnits
  return getLayerValues(layer).subarray(offset, offset + channelUnits)
}

function getLayerShape(tfLayer: tf.layers.Layer, layerPos: LayerPos, task?: string) {
  // nextToken: output layer shows only the prediction at the current position (see next-token.ts)
  const isSeqOutput = layerPos === "output" && task === "nextToken"
  const tfShape = tfLayer.outputShape as number[]
  const outputShape = isSeqOutput ? [tfShape[0], tfShape[tfShape.length - 1]] : tfShape
  const units = isSeqOutput ? outputShape[1] : getUnits(tfLayer)
  return { outputShape, units }
}

function createMeshRef() {
  return { current: null } as React.RefObject<InstancedMesh | null>
}

function createGroupRef() {
  return { current: null } as GroupRef
}

// Activations of all layers share a few large storage buffers ("pages"), each layer reads from its offset.
// This way all layers can use the same material, so three.js only has to build the shader once.
// Page size = WebGPU default limit for maxStorageBufferBindingSize (128 MiB)
const MAX_PAGE_UNITS = (128 * 1024 * 1024) / 4

interface BufferSlot {
  page: ActivationsPage
  offset: number
}

interface ModelBuffers {
  slots: Map<number, BufferSlot> // layerIndex -> slot
  scales: ActivationsPage
}

// keyed by model (not by name): models that share a name never share slots
const buffersCache = new WeakMap<tf.LayersModel, Map<string | undefined, ModelBuffers>>() // model -> task -> buffers

// allocates slots for all layers that might be shown (incl. hidden layers), so buffers don't change when toggling them
function getModelBuffers(model: tf.LayersModel, modelKey: string, task?: string): ModelBuffers {
  let modelCache = buffersCache.get(model)
  if (!modelCache) {
    modelCache = new Map()
    buffersCache.set(model, modelCache)
  }
  const cached = modelCache.get(task)
  if (cached) return cached
  const key = `${modelKey}_${task}`
  const pageLayers: { layerIndex: number; offset: number }[][] = [[]]
  let pageUnits = 0
  const pageSizes: number[] = []
  for (const [layerIndex, tfLayer] of model.layers.entries()) {
    if (!isVisible(tfLayer)) continue
    const { units } = getLayerShape(tfLayer, getLayerPos(layerIndex, model), task)
    if (pageUnits > 0 && pageUnits + units > MAX_PAGE_UNITS) {
      pageSizes.push(pageUnits)
      pageLayers.push([])
      pageUnits = 0
    }
    pageLayers[pageLayers.length - 1].push({ layerIndex, offset: pageUnits })
    pageUnits += units
  }
  pageSizes.push(pageUnits)

  const slots: ModelBuffers["slots"] = new Map()
  pageLayers.forEach((layers, pageIdx) => {
    const size = Math.max(pageSizes[pageIdx], 1)
    const page = new ActivationsPage(size, `${key}_activations_${pageIdx}`, "activations")
    for (const { layerIndex, offset } of layers) slots.set(layerIndex, { page, offset })
  })
  // one more for the start slot, see getStartSlotIndex
  const scales = new ActivationsPage(model.layers.length + 1, `${key}_scales`, "activationScales")
  const buffers = { slots, scales }
  modelCache.set(task, buffers)
  return buffers
}

function disposeBuffers(model: tf.LayersModel) {
  for (const { slots, scales } of buffersCache.get(model)?.values() ?? []) {
    for (const page of new Set([...slots.values()].map((s) => s.page))) page.dispose()
    scales.dispose()
  }
}

// the visible layers that feed a layer, in the order of its inputs
// invisible layers (e.g. Flatten) are skipped: their inputs are used instead
export function getInputTfLayers(tfLayer: tf.layers.Layer, nodeIdx = getNodeIdx(tfLayer)) {
  const node = tfLayer.inboundNodes[nodeIdx]
  const inputLayers = new Set<tf.layers.Layer>()
  for (const [i, inboundLayer] of (node?.inboundLayers ?? []).entries()) {
    const inboundNodeIdx = node.nodeIndices[i] ?? 0
    // shared layers: only the visualized call is shown, other calls are skipped like invisible layers
    const isShown = isVisible(inboundLayer) && inboundNodeIdx === getNodeIdx(inboundLayer)
    if (isShown) inputLayers.add(inboundLayer)
    else for (const l of getInputTfLayers(inboundLayer, inboundNodeIdx)) inputLayers.add(l)
  }
  return [...inputLayers]
}

function hasInboundLayers(tfLayer: tf.layers.Layer) {
  return !!tfLayer.inboundNodes[getNodeIdx(tfLayer)]?.inboundLayers.length
}

export function isVisible(layer: tf.layers.Layer) {
  const className = layer.getClassName()
  const layerDef = getLayerDef(className)
  // the output layer is always visible, even an Activation (e.g. softmax after a tied ReversibleEmbedding)
  const isOutput = layer.outboundNodes.length === 0
  return !layerDef?.isInvisible || isOutput
}

function getLayerPos(layerIndex: number, model: tf.LayersModel): LayerPos {
  if (layerIndex === 0) return "input"
  else if (layerIndex === model.layers.length - 1) return "output"
  else return "hidden"
}
