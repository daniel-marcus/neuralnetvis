import * as tf from "@tensorflow/tfjs"
import { SEQUENCE_CONTRAST } from "@/data/utils"
import { getSingleOutput } from "./get-layer-activations"
import { getGpuBuffer, submitPendingCommands } from "./free-gpu-buffers"
import { TokenWindow } from "./token-window"
import type { TypedWebGPUBackend } from "@/utils/webgpu"
import type { NeuronLayer } from "@/neuron-layers"

const FLOAT_BYTES = Float32Array.BYTES_PER_ELEMENT
// long texts in chunks: less memory (the new positions of all layers exist at the same time), and the page can
// render in between. Smaller ones for large models (LFM3: 28 positions)
const MAX_CHUNK_SIZE = 64
const MAX_CHUNK_BYTES = 128e6 // of the hidden layers

/**
 * Token models with WebGPU: writes the new positions of the hidden layers into the buffers of the scene, which show the
 * last positions of the text (TokenWindow). The buffers get the raw values, the shader normalizes them as
 * normalizeSequence (see materials.ts): the scale depends on the whole text, so it changes with every token
 */
export class SceneWriter {
  readonly hiddenLayers: NeuronLayer[]
  readonly outputs: tf.SymbolicTensor[] // of the hidden layers
  readonly chunkSize: number // max. positions at once
  // the buffers can have a text from a previous instance (e.g. hidden layers hidden and shown again)
  window: TokenWindow
  private buffers: (GPUBuffer | undefined)[] = []
  private sums?: tf.Tensor1D // absolute values per hidden layer
  private numSummed = 0 // positions in the sums
  private numSkipped = 0 // since the last update of the scales

  // scaleInterval: the scales need two programs per layer. While the text grows token by token, only every n-th one
  // updates them (as a sample of the text)
  constructor(
    layers: NeuronLayer[],
    numPositions: number,
    private backend: TypedWebGPUBackend,
    private scaleInterval = 1,
  ) {
    // the input layer stays neutral (zeros), the output layer is not written here
    this.hiddenLayers = layers.filter((l) => l.layerPos === "hidden")
    this.outputs = this.hiddenLayers.map(({ tfLayer }) => getSingleOutput(tfLayer))
    if (this.outputs.some((o) => o.shape.length !== 3)) throw new Error("not a sequence model")
    const unitsPerPosition = this.outputs.reduce((sum, o) => sum + o.shape[2]!, 0)
    const maxPositions = Math.floor(MAX_CHUNK_BYTES / (unitsPerPosition * FLOAT_BYTES))
    this.chunkSize = Math.min(Math.max(maxPositions, 1), MAX_CHUNK_SIZE)
    this.window = new TokenWindow(numPositions)
  }

  // Before a write. true: the buffers are new and empty, e.g. the scene was closed and opened again
  updateBuffers() {
    const buffers = this.hiddenLayers.flatMap(({ page, scales }) =>
      [page, scales].map((p) => {
        p.createGpuBuffer(this.backend) // if not mounted yet
        return this.backend.get(p.attribute)?.buffer
      }),
    )
    const isNew = buffers.some((b, i) => b !== this.buffers[i])
    this.buffers = buffers
    if (isNew) this.window = new TokenWindow(this.window.size)
    return isNew
  }

  // count new positions from start on. rows: [1, count, units] per hidden layer
  write(start: number, count: number, rows: tf.Tensor[]) {
    const { device } = this.backend
    const { parts, cleared, isContinued } = this.window.write(start, count)
    if (!rows.length) return // no hidden layers
    const scales = this.updateScales(rows, count, isContinued)
    const scaleValues = scales && tf.unstack(scales)
    submitPendingCommands() // of tfjs: they compute the tensors that are copied here

    const encoder = device.createCommandEncoder()
    const copy = (
      tensor: tf.Tensor,
      target: GPUBuffer,
      offset: number,
      from = 0,
      size?: number,
    ) => {
      const source = getGpuBuffer(tensor)
      const numValues = size ?? tensor.size
      if (source) {
        const bytes = numValues * FLOAT_BYTES
        encoder.copyBufferToBuffer(source, from * FLOAT_BYTES, target, offset * FLOAT_BYTES, bytes)
      } else {
        const values = tensor.dataSync().subarray(from, from + numValues)
        device.queue.writeBuffer(target, offset * FLOAT_BYTES, values as Float32Array<ArrayBuffer>)
      }
    }
    for (const [i, layer] of this.hiddenLayers.entries()) {
      const [target, scaleTarget] = [this.buffers[2 * i], this.buffers[2 * i + 1]]
      if (!target || !scaleTarget) continue
      const units = rows[i].shape[2]!
      const getOffset = (slot: number) => layer.bufferOffset + slot * units
      for (const { slot, offset, count: n } of parts)
        copy(rows[i], target, getOffset(slot), offset * units, n * units)
      for (const { slot, count: n } of cleared)
        encoder.clearBuffer(target, getOffset(slot) * FLOAT_BYTES, n * units * FLOAT_BYTES)
      if (scaleValues) copy(scaleValues[i], scaleTarget, layer.index)
    }
    this.writeStartSlot()
    device.queue.submit([encoder.finish()])
    tf.dispose([scales, scaleValues ?? []].filter((t) => !!t))
  }

  // back to an empty text. otherLayers: not written here, but shown with it (output)
  clear(otherLayers: NeuronLayer[] = []) {
    this.updateBuffers()
    const { device } = this.backend
    const encoder = device.createCommandEncoder()
    for (const { page, bufferOffset, numNeurons } of [...this.hiddenLayers, ...otherLayers]) {
      const buffer = this.backend.get(page.attribute)?.buffer
      if (buffer) encoder.clearBuffer(buffer, bufferOffset * FLOAT_BYTES, numNeurons * FLOAT_BYTES)
    }
    this.window = new TokenWindow(this.window.size, true)
    this.writeStartSlot()
    device.queue.submit([encoder.finish()])
    this.resetScales()
  }

  // right before the values in the same queue: no frame in between
  private writeStartSlot() {
    const [layer] = this.hiddenLayers
    const target = this.buffers[1]
    if (!target) return
    const offset = getStartSlotIndex(layer) * FLOAT_BYTES
    this.backend.device.queue.writeBuffer(target, offset, new Float32Array([this.window.startSlot]))
  }

  // As in normalizeSequence: proportional to the mean absolute value of the text. Longer than the window: earlier
  // positions count less and less
  private updateScales(rows: tf.Tensor[], count: number, isContinued: boolean) {
    const { size } = this.window
    if (!isContinued) this.numSummed = 0
    const isSkipped = count === 1 && this.numSummed >= this.scaleInterval
    if (isSkipped && ++this.numSkipped < this.scaleInterval) return
    this.numSkipped = 0
    const prev = this.numSummed ? this.sums : undefined
    const numPrev = Math.min(this.numSummed, Math.max(size - count, 0))
    const decay = numPrev / Math.max(this.numSummed, 1)
    const sums = tf.tidy(() => {
      const newSums = tf.concat1d(rows.map((r) => r.abs().sum().as1D()))
      if (!prev) return newSums
      return (decay < 1 ? prev.mul<tf.Tensor1D>(decay) : prev).add<tf.Tensor1D>(newSums)
    })
    this.sums?.dispose()
    this.sums = tf.keep(sums)
    this.numSummed = numPrev + count
    return tf.tidy(() => {
      const factors = rows.map((r) => SEQUENCE_CONTRAST / (this.numSummed * r.shape[2]!))
      return sums.mul<tf.Tensor1D>(tf.tensor1d(factors)).maximum<tf.Tensor1D>(1e-7)
    })
  }

  private resetScales() {
    this.sums?.dispose()
    this.sums = undefined
    this.numSummed = 0
    this.numSkipped = 0
  }

  dispose() {
    this.resetScales()
  }
}

// the slot of the first shown position is stored after the scales of all layers
export const getStartSlotIndex = ({ scales }: Pick<NeuronLayer, "scales">) => scales.size - 1
