import * as tf from "@tensorflow/tfjs"
import { IncrementalActivations } from "./incremental-activations"
import { SceneWriter } from "./scene-writer"
import type { TypedWebGPUBackend } from "@/utils/webgpu"
import type { NeuronLayer } from "@/neuron-layers"

/**
 * Token models with WebGPU: computes the new positions of a growing text and writes only these into the buffers of the
 * scene. The previous positions are not kept anywhere else (LFM2.5: 392 MB for all layers)
 */
export class SceneActivations {
  private incremental: IncrementalActivations
  private writer: SceneWriter

  // throws if the model has layers that can't be computed incrementally
  constructor(model: tf.LayersModel, layers: NeuronLayer[], backend: TypedWebGPUBackend) {
    this.writer = new SceneWriter(layers, model.inputs[0].shape[1]!, backend)
    const outputs = [...this.writer.outputs, model.outputs[0]]
    this.incremental = new IncrementalActivations(model, outputs, { keepRows: false })
  }

  // returns the model output at the last token [1, 1, vocab], undefined if aborted or disposed
  async update(tokens: number[], shouldAbort?: () => boolean): Promise<tf.Tensor | undefined> {
    if (this.writer.updateBuffers()) this.incremental.reset()
    let end = this.incremental.countCached(tokens)
    for (;;) {
      end = Math.min(end + this.writer.chunkSize, tokens.length)
      const result = this.incremental.advance(tokens.slice(0, end))
      if (!result) return
      const { start, rows, output } = result
      if (end > start) this.writer.write(start, end - start, rows)
      tf.dispose(rows)
      if (end === tokens.length) return output
      output.dispose()
      await new Promise((resolve) => setTimeout(resolve, 0))
      if (shouldAbort?.()) return
    }
  }

  // e.g. new LoRA adapter: same model, new outputs
  reset() {
    this.incremental.reset()
  }

  dispose() {
    this.incremental.dispose()
    this.writer.dispose()
  }
}
