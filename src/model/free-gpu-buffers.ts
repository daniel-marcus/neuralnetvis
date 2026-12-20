import * as tf from "@tensorflow/tfjs"

// tfjs' BufferManager (WebGPU backend, private)
interface BufferManager {
  freeBuffers: Map<string, GPUBuffer[]> // by size and usage
  numFreeBuffers: number
  numBytesUsed: number
  numBytesAllocated: number
}

export const MAX_UNUSED_BYTES = 512e6 // GPU buffers that tfjs keeps for new tensors

/**
 * Destroys the unused GPU buffers if they take more than maxBytes. tfjs keeps them to use them again for tensors
 * with exactly the same size, but never frees them. With a KV cache the sizes change with every token: LFM2.5
 * after 1900 tokens would keep another ~46 MB per generated token.
 */
export function freeUnusedGpuBuffers(maxBytes: number) {
  const { bufferManager } = tf.backend() as { bufferManager?: BufferManager }
  if (bufferManager) trimBuffers(bufferManager, maxBytes)
}

// tfjs collects the commands of several kernels before it submits them
export function submitPendingCommands() {
  const backend = tf.backend() as {
    commandEncoder?: GPUCommandEncoder | null
    endComputePassEncoder?: () => void
    submitQueue?: () => void
  }
  if (backend.commandEncoder) {
    backend.endComputePassEncoder?.()
    backend.submitQueue?.()
  }
}

// the buffer with the values of a tensor, without a copy (as in tensor.dataToGPU). Undefined: values on the CPU
export function getGpuBuffer(tensor: tf.Tensor) {
  const { tensorMap } = tf.backend() as {
    tensorMap?: { get: (dataId: object) => { resource?: GPUBuffer } | undefined }
  }
  return tensorMap?.get(tensor.dataId)?.resource
}

/**
 * Frees everything that tfjs doesn't use anymore, e.g. after a model was disposed. Submits the pending commands
 * first: until then, tfjs holds back the disposed tensors they use (e.g. the weights of a stopped generation)
 */
export function freeAllUnusedGpuBuffers() {
  submitPendingCommands()
  freeUnusedGpuBuffers(0)
}

// Buffers of commands that are not submitted yet are not in freeBuffers (see disposeData in backend_webgpu.js),
// destroying buffers of submitted ones is safe
export function trimBuffers(manager: BufferManager, maxBytes: number) {
  if (manager.numBytesAllocated - manager.numBytesUsed <= maxBytes) return
  for (const buffers of manager.freeBuffers.values()) {
    for (const buffer of buffers) {
      manager.numBytesAllocated -= buffer.size
      manager.numFreeBuffers--
      buffer.destroy()
    }
    buffers.length = 0 // releaseBuffer expects the entries of the used buffers: not deleted
  }
}
