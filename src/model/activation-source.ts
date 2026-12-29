import * as tf from "@tensorflow/tfjs"
import { isWebGPUBackend } from "@/utils/webgpu"
import { getLayerActivationsAsync, getSingleOutput } from "./get-layer-activations"
import { IncrementalActivations } from "./incremental-activations"
import { SceneActivations } from "./scene-activations"
import type Backend from "three/src/renderers/common/Backend.js"
import type { Sample } from "@/data"
import type { NeuronLayer } from "@/neuron-layers"

interface ComputeOptions {
  seqPos?: number // nextToken: only the output at this position, for incremental sources the last token of the text
  shouldAbort?: () => boolean
}

interface ComputedLayer {
  layer: NeuronLayer
  tensor: tf.Tensor // has to be disposed by the caller
}

/** Computes the activations of a model for the visualization. There are different ways, see createActivationSource */
export interface ActivationSource {
  updatesAllLayers: boolean // not only the requested ones
  // The layers that still have to be normalized and uploaded. undefined if aborted
  compute(
    sample: Sample,
    layers: NeuronLayer[],
    options?: ComputeOptions,
  ): Promise<ComputedLayer[] | undefined>
  reset(): void // same model, new outputs, e.g. new LoRA adapter
  dispose(): void
}

interface SourceProps {
  model: tf.LayersModel
  layers: NeuronLayer[]
  backend: Backend
  isNextToken: boolean
}

export function createActivationSource(props: SourceProps): ActivationSource {
  const { model, layers, backend, isNextToken } = props
  if (!isNextToken) return createFullPassSource(model)
  try {
    return isWebGPUBackend(backend) && tf.getBackend() === "webgpu"
      ? createSceneSource(new SceneActivations(model, layers, backend))
      : createIncrementalSource(new IncrementalActivations(model, getOutputs(layers)))
  } catch {
    return createFullPassSource(model) // layers that mix positions, e.g. LSTM
  }
}

// a full forward pass that yields to the main thread (rendering, input), see getLayerActivationsAsync
function createFullPassSource(model: tf.LayersModel): ActivationSource {
  return {
    updatesAllLayers: false,
    async compute(sample, layers, { seqPos, shouldAbort } = {}) {
      const outputs = getOutputs(layers)
      const tensors = await getLayerActivationsAsync(model, sample.xTensor, outputs, {
        shouldAbort,
      })
      return tensors && toComputedLayers(layers, tensors, seqPos)
    },
    reset() {},
    dispose() {},
  }
}

// nextToken: only the new positions of a growing text
function createIncrementalSource(incremental: IncrementalActivations): ActivationSource {
  return {
    updatesAllLayers: false,
    async compute(sample, layers, { seqPos } = {}) {
      const tensors = incremental.update(getTokens(sample, seqPos), getOutputs(layers))
      return tensors && toComputedLayers(layers, tensors, 0) // the output is computed only at seqPos
    },
    reset: () => incremental.reset(),
    dispose: () => incremental.dispose(),
  }
}

// nextToken with WebGPU: writes the hidden layers into the scene's buffers, only the output layer is left
function createSceneSource(scene: SceneActivations): ActivationSource {
  return {
    updatesAllLayers: true,
    async compute(sample, layers, { seqPos, shouldAbort } = {}) {
      const output = await scene.update(getTokens(sample, seqPos), shouldAbort)
      if (!output) return
      const outputLayers = layers.filter((l) => l.layerPos === "output")
      if (outputLayers.length) return toComputedLayers(outputLayers, [output], 0)
      output.dispose()
      return []
    },
    reset: () => scene.reset(),
    dispose: () => scene.dispose(),
  }
}

const getOutputs = (layers: NeuronLayer[]) => layers.map(({ tfLayer }) => getSingleOutput(tfLayer))

const getTokens = ({ X }: Sample, seqPos = X.length - 1) => Array.from(X.slice(0, seqPos + 1))

// outputPos: only this position of the output layer
function toComputedLayers(
  layers: NeuronLayer[],
  tensors: tf.Tensor[],
  outputPos?: number,
): ComputedLayer[] {
  return layers.map((layer, i) => {
    const tensor = tensors[i]
    if (outputPos === undefined || layer.layerPos !== "output") return { layer, tensor }
    const prediction = tf.tidy(
      () => tensor.slice([0, outputPos, 0], [1, 1, -1]).reshape([1, -1]), // [1, seqLen, vocab] -> [1, vocab]
    )
    tensor.dispose()
    return { layer, tensor: prediction }
  })
}
