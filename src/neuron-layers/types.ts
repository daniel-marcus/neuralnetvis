import type * as tf from "@tensorflow/tfjs"
import type * as THREE from "three/webgpu"
import type { RefObject } from "react"
import type { MeshParams } from "@/neuron-layers/layout"
import type { LayerConfigMap } from "@/model/layers/types"
import type { ActivationsPage } from "./activations-page"

// Types for Layers

export type LayerType = keyof LayerConfigMap // keyof typeof tf.layers?
export type LayerPos = "input" | "hidden" | "output"

export type MeshRef = RefObject<THREE.InstancedMesh | null>
export type GroupRef = RefObject<THREE.Group | null>

export interface NeuronLayer {
  lid: string // for React keys: `${model.name}_${modelLoadState}_${tfLayer.name}_${units}`
  index: number
  layerType: LayerType
  layerPos: LayerPos
  tfLayer: tf.layers.Layer
  outputShape: number[] // as visualized, usually tfLayer.outputShape (nextToken output: current position only)
  numNeurons: number
  numBiases: number // for Dense layers = units (per position), for Conv2D = numFilters
  meshRefs: MeshRef[] // color layers: 1 per channel, otherwise 1 for layer (empty refs: layer is textured only)
  groupRefs: GroupRef[] // parent groups of the meshes, to find neurons of textured layers (see getNeuronWorldMatrix)
  meshParams: MeshParams
  inputLayers: NeuronLayer[] // the visible layers that feed this layer (e.g. through Flatten), might not be mounted
  prevLayer?: NeuronLayer // the first input layer, e.g. for weights (Add etc. have more than one input)
  hasLabels?: boolean
  hasColorChannels: boolean
  page: ActivationsPage // activation colors (not reactive), shared by multiple layers, see bufferOffset
  bufferOffset: number // start index of this layer's activations in the page
  scales: ActivationsPage // one value per layer (at its index) and the start slot, shared by all layers of the model, see materials.ts
}

// Types for Neurons

export type Nid = string // layerIndex_neuronIndex
export type Index3D = [number, number, number] // height, width, depth

export type Neuron = {
  index: number
  nid: Nid
  index3d: Index3D
  channelIdx: number
  indexInChannel: number
  layer: NeuronLayer
  meshRef: MeshRef
  inputs: NeuronInput[] // one per input layer
  inputIdxs: Uint32Array // neuron indices in the previous layer (= first input)
}

export type NeuronInput = {
  layer: NeuronLayer
  idxs: Uint32Array // neuron indices in the input layer
}

export type NeuronState = {
  rawInput?: number
  activation?: number
  weights?: number[]
  bias?: number
}

export type NeuronStateful = Neuron & NeuronState
