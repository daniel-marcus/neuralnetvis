import * as tf from "@tensorflow/tfjs"
import { SEQUENCE_CONTRAST } from "@/data/utils"
import { getSingleOutput } from "./get-layer-activations"
import { getGpuBuffer, submitPendingCommands } from "./free-gpu-buffers"
import { IncrementalActivations } from "./incremental-activations"
import type { TypedWebGPUBackend } from "@/utils/webgpu"
import type { NeuronLayer } from "@/neuron-layers"

const FLOAT_BYTES = Float32Array.BYTES_PER_ELEMENT
// long texts in chunks: less memory (the new positions of all layers exist at the same time), and the page can
// render in between. Smaller ones for large models (LFM3: 28 positions)
const MAX_CHUNK_SIZE = 64
const MAX_CHUNK_BYTES = 128e6 // of the hidden layers

/**
 * Token models with WebGPU: computes the new positions of a growing text and writes only these into the buffers of the
 * scene. The previous positions are not kept anywhere else (LFM2.5: 392 MB for all layers). The buffers get the raw
 * values, the shader normalizes them as normalizeSequence (see materials.ts): the scale depends on the whole text, so
 * it changes with every token
 */
export class SceneActivations {
  private incremental: IncrementalActivations
  private chunkSize: number
  private hiddenLayers: NeuronLayer[]
  private sums?: tf.Tensor1D // absolute values of the text so far, per hidden layer
  // positions in the buffers that may not be zero. At first all of them: the buffers belong to the model, they can have a
  // text from a previous instance (e.g. hidden layers hidden and shown again)
  private numWritten: number
  private buffers: (GPUBuffer | undefined)[] = []

  // throws if the model has layers that can't be computed incrementally
  constructor(
    model: tf.LayersModel,
    layers: NeuronLayer[],
    private backend: TypedWebGPUBackend,
  ) {
    // the input layer stays neutral (zeros), the output layer is returned by update()
    this.hiddenLayers = layers.filter((l) => l.layerPos === "hidden")
    const outputs = this.hiddenLayers.map(({ tfLayer }) => getSingleOutput(tfLayer))
    if (outputs.some((o) => o.shape.length !== 3)) throw new Error("not a sequence model")
    const unitsPerPosition = outputs.reduce((sum, o) => sum + o.shape[2]!, 0)
    const maxPositions = Math.floor(MAX_CHUNK_BYTES / (unitsPerPosition * FLOAT_BYTES))
    this.chunkSize = Math.min(Math.max(maxPositions, 1), MAX_CHUNK_SIZE)
    this.numWritten = model.inputs[0].shape[1]!
    const modelOutput = model.outputs[0]
    this.incremental = new IncrementalActivations(model, [...outputs, modelOutput], {
      keepRows: false,
    })
  }

  // returns the model output at the last token [1, 1, vocab], undefined if aborted or disposed
  async update(tokens: number[], shouldAbort?: () => boolean): Promise<tf.Tensor | undefined> {
    const buffers = this.getBuffers()
    // e.g. the scene was closed and opened again: the new buffers are empty
    if (buffers.some((b, i) => b !== this.buffers[i])) this.incremental.reset()
    this.buffers = buffers
    let end = this.incremental.countCached(tokens)
    for (;;) {
      end = Math.min(end + this.chunkSize, tokens.length)
      const result = this.incremental.advance(tokens.slice(0, end))
      if (!result) return
      const { start, rows, output } = result
      if (rows.length) this.write(start, rows)
      tf.dispose(rows)
      if (end === tokens.length) return output
      output.dispose()
      await new Promise((resolve) => setTimeout(resolve, 0))
      if (shouldAbort?.()) return
    }
  }

  private getBuffers() {
    return this.hiddenLayers.flatMap(({ page, scales }) =>
      [page, scales].map((p) => {
        p.createGpuBuffer(this.backend) // if not mounted yet
        return this.backend.get(p.attribute)?.buffer
      }),
    )
  }

  // rows: the positions from start on, [1, T, units] per hidden layer
  private write(start: number, rows: tf.Tensor[]) {
    const { device } = this.backend
    const end = start + rows[0].shape[1]!
    const scales = this.updateScales(rows, start, end)
    const scaleValues = tf.unstack(scales)
    submitPendingCommands() // of tfjs: they compute the tensors that are copied here

    const encoder = device.createCommandEncoder()
    const copy = (tensor: tf.Tensor, target: GPUBuffer, offset: number) => {
      const source = getGpuBuffer(tensor)
      const size = tensor.size * FLOAT_BYTES
      if (source) encoder.copyBufferToBuffer(source, 0, target, offset, size)
      else device.queue.writeBuffer(target, offset, tensor.dataSync() as Float32Array<ArrayBuffer>)
    }
    for (const [i, layer] of this.hiddenLayers.entries()) {
      const [target, scaleTarget] = [this.buffers[2 * i], this.buffers[2 * i + 1]]
      if (!target || !scaleTarget) continue
      const units = rows[i].shape[2]!
      const getOffset = (position: number) => (layer.bufferOffset + position * units) * FLOAT_BYTES
      copy(rows[i], target, getOffset(start))
      copy(scaleValues[i], scaleTarget, layer.index * FLOAT_BYTES)
      // started over with a shorter text: the rest of the previous one
      const numOld = this.numWritten - end
      if (start === 0 && numOld > 0)
        encoder.clearBuffer(target, getOffset(end), numOld * units * FLOAT_BYTES)
    }
    device.queue.submit([encoder.finish()])
    this.numWritten = end
    tf.dispose([scales, ...scaleValues])
  }

  // as in normalizeSequence: proportional to the mean absolute value of the text
  private updateScales(rows: tf.Tensor[], start: number, end: number) {
    const prev = this.sums
    const sums = tf.tidy(() => {
      const newSums = tf.concat1d(rows.map((r) => r.abs().sum().as1D()))
      return start > 0 && prev ? prev.add<tf.Tensor1D>(newSums) : newSums
    })
    this.sums = tf.keep(sums)
    prev?.dispose()
    return tf.tidy(() => {
      const factors = rows.map((r) => SEQUENCE_CONTRAST / (end * r.shape[2]!))
      return sums.mul<tf.Tensor1D>(tf.tensor1d(factors)).maximum<tf.Tensor1D>(1e-7)
    })
  }

  // e.g. new LoRA adapter: same model, new outputs
  reset() {
    this.incremental.reset()
  }

  dispose() {
    this.incremental.dispose()
    this.sums?.dispose()
    this.sums = undefined
  }
}
