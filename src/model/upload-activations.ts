import * as tf from "@tensorflow/tfjs"
import { isDebug } from "@/store"
import { isWebGPUBackend } from "@/utils/webgpu"
import { getLayerValues } from "@/neuron-layers/layers"
import type Backend from "three/src/renderers/common/Backend.js"
import type { NeuronLayer } from "@/neuron-layers"
import type { UserData } from "@/scene-views/3d-model/layer-instanced"

interface UploadProps {
  backend: Backend
  normalized: tf.Tensor<tf.Rank>
  layer: NeuronLayer
}

// Writes the normalized activations into the layer's slot of the shared buffer. Returns them if they had to be
// downloaded for that (no WebGPU, or the copy failed)
export async function uploadActivations({ backend, normalized, layer }: UploadProps) {
  // WebGPU: try to copy the buffer directly in GPU
  if (tryWebGPUUpdate({ backend, normalized, layer })) return
  // fallback if WebGPU is not available or failed: WASM/WebGL via CPU
  return fallbackCPUUpdate({ normalized, layer })
}

// WebGPU: buffers exist after the layers have been rendered
export function hasGPUBuffers(backend: Backend, layers: NeuronLayer[]) {
  if (!isWebGPUBackend(backend)) return false
  return layers.every((l) => !!backend.get(l.page.attribute)?.buffer)
}

function tryWebGPUUpdate({ backend, normalized, layer }: UploadProps) {
  let success = false
  if (isWebGPUBackend(backend) && tf.getBackend() === "webgpu") {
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

async function fallbackCPUUpdate({ normalized, layer }: Omit<UploadProps, "backend">) {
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
