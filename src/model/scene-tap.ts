import * as tf from "@tensorflow/tfjs"
import { SceneWriter } from "./scene-writer"
import { uploadActivations } from "./upload-activations"
import type { TokenModelTap } from "@/agent/backends/tfjs"
import type { TypedWebGPUBackend } from "@/utils/webgpu"
import type { NeuronLayer } from "@/neuron-layers"
import type { TappedRows } from "./incremental-activations"

const SCALE_INTERVAL = 16 // tokens
const UI_INTERVAL = 100 // ms

interface SceneTapCallbacks {
  onWrite?: () => void // the buffers have new values
  onText?: (tokens: number[]) => void // the shown positions
  onOutput?: (layer: NeuronLayer, probs: Float32Array) => void // for the next token
  onClear?: (outputLayer?: NeuronLayer) => void // there is no text anymore
}

/**
 * Shows what a TfjsTokenModel computes while it generates (chat): the hidden layers of the last positions are written
 * into the buffers of the scene with every token. The text and the predictions need JS (React, reading the
 * probabilities of the whole vocabulary), they are updated less often
 */
export class SceneTap implements TokenModelTap {
  readonly outputs: tf.SymbolicTensor[]
  readonly numPositions: number
  readonly chunkSize: number
  private writer: SceneWriter
  private outputLayer?: NeuronLayer
  private latest?: { logits: tf.Tensor; tokens: readonly number[] }
  private timeout?: ReturnType<typeof setTimeout>
  private isUpdating = false
  private lastUpdate = 0
  private numCleared = 0
  private isDisposed = false

  constructor(
    model: tf.LayersModel,
    layers: NeuronLayer[],
    private backend: TypedWebGPUBackend,
    private callbacks: SceneTapCallbacks = {},
  ) {
    this.numPositions = model.inputs[0].shape[1]!
    this.writer = new SceneWriter(layers, this.numPositions, backend, SCALE_INTERVAL)
    this.outputs = this.writer.outputs
    this.chunkSize = this.writer.chunkSize
    this.outputLayer = layers.find((l) => l.layerPos === "output")
  }

  onRows = ({ start, rows, output, tokens }: TappedRows) => {
    if (this.isDisposed) return
    this.writer.updateBuffers()
    this.writer.write(start, tokens.length - start, rows)
    this.callbacks.onWrite?.()
    this.latest?.logits.dispose()
    this.latest = { logits: tf.keep(output.clone()), tokens }
    this.scheduleUpdate()
  }

  // the text is gone, e.g. a new conversation
  clear() {
    if (this.isDisposed) return
    this.numCleared++ // an update that is still reading is outdated
    this.dropUpdate()
    this.writer.clear(this.outputLayer && [this.outputLayer])
    this.callbacks.onClear?.(this.outputLayer)
    this.callbacks.onWrite?.()
  }

  private dropUpdate() {
    clearTimeout(this.timeout)
    this.timeout = undefined
    this.latest?.logits.dispose()
    this.latest = undefined
  }

  private scheduleUpdate() {
    if (this.timeout || this.isUpdating || this.isDisposed) return
    const delay = Math.max(this.lastUpdate + UI_INTERVAL - performance.now(), 0)
    this.timeout = setTimeout(() => void this.updateUi(), delay)
  }

  private async updateUi() {
    this.timeout = undefined
    const { latest, outputLayer, backend, callbacks, numCleared } = this
    if (!latest) return
    this.latest = undefined
    this.isUpdating = true
    this.lastUpdate = performance.now()
    const { start, end } = this.writer.window
    const probs = tf.tidy(() => tf.softmax(latest.logits.reshape([1, -1])))
    latest.logits.dispose()
    try {
      if (outputLayer) await uploadActivations({ backend, normalized: probs, layer: outputLayer })
      const values = (await probs.data()) as Float32Array
      if (this.isDisposed || numCleared !== this.numCleared) return
      // both at once: otherwise the text would be ahead of the predictions
      const tokens = latest.tokens.slice(start, end)
      while (tokens.at(-1) === -1) tokens.pop() // the last one can still be on the GPU
      callbacks.onText?.(tokens)
      if (outputLayer) callbacks.onOutput?.(outputLayer, values)
      callbacks.onWrite?.()
    } catch (e) {
      console.error("Error updating the scene", e) // the generation continues
    } finally {
      probs.dispose()
      this.isUpdating = false
      if (this.latest) this.scheduleUpdate()
    }
  }

  dispose() {
    this.isDisposed = true
    this.dropUpdate()
    this.writer.dispose()
  }
}
