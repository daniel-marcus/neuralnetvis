import * as tf from "@tensorflow/tfjs"
import { normalize, normalizeSequence, scaleNormalize } from "@/data/utils"
import { getTokenAttribution } from "./token-attribution"
import type { Sample } from "@/data"
import type { TokenizerType } from "@/data/tokenizer"
import type { Dataset } from "@/data/types"
import type { NeuronLayer } from "@/neuron-layers"
import type { ActivationStats } from "./activation-stats"

// Activations -> colors of the neurons [-1, 1]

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

export interface TokenInput {
  tokenizer: TokenizerType
  task?: Dataset["task"]
}

// token ids as colors don't mean anything: classification shows the impact of each token on the prediction,
// nextToken stays neutral (fill instead of zeros: created on the GPU, so the buffer can be copied directly)
export function getTokenInputColors(
  model: tf.LayersModel,
  sample: Sample,
  { tokenizer, task }: TokenInput,
) {
  return task === "classification"
    ? getTokenAttribution(model, sample.xTensor, sample.X, tokenizer)
    : tf.fill(sample.xTensor.shape, 0)
}
