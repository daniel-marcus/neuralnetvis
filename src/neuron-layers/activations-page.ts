import * as THREE from "three/webgpu"
import { storage } from "three/tsl"
import { isWebGPUBackend, type TypedWebGPUBackend } from "@/utils/webgpu"
import type Backend from "three/src/renderers/common/Backend.js"

const EMPTY = new Float32Array(0)

/**
 * A storage buffer for the shaders, shared by many layers. With WebGPU the values usually exist only on the GPU (LFM2.5:
 * 392 MB): the buffer is created here instead of by three.js, which would upload a JS array of the same size.
 * The JS array is created when it's needed: values that are computed on the CPU, WebGL fallback
 */
export class ActivationsPage {
  readonly attribute: THREE.StorageBufferAttribute
  readonly storageNode: THREE.StorageBufferNode<"float">
  private values?: Float32Array
  private backend?: TypedWebGPUBackend

  // nodeName: fixed name of the WGSL variable. Otherwise it's named after the node id, making every page's shader unique
  constructor(
    readonly size: number,
    name: string,
    nodeName: string,
  ) {
    this.attribute = new THREE.StorageBufferAttribute(EMPTY, 1)
    Object.assign(this.attribute, { name, count: size })
    // three.js reads the array when it creates the buffer itself, and keeps it in its bindings
    Object.defineProperty(this.attribute, "array", {
      get: () => this.values ?? (this.hasGpuBuffer() ? EMPTY : new Float32Array(size)),
      set: () => {},
    })
    this.storageNode = storage(this.attribute, "float", size).setName(nodeName)
  }

  getValues() {
    return (this.values ??= new Float32Array(this.size))
  }

  private hasGpuBuffer() {
    return !!this.backend?.get(this.attribute)?.buffer
  }

  // before the first render: three.js skips attributes that already have a buffer (see createAttribute in
  // WebGPUAttributeUtils.js). WebGPU initializes the buffer with zeros
  createGpuBuffer(backend: Backend) {
    if (!isWebGPUBackend(backend) || this.values) return
    this.backend = backend
    const data = backend.get(this.attribute)
    if (!data || data.buffer) return
    const { STORAGE, VERTEX, COPY_SRC, COPY_DST } = GPUBufferUsage
    data.buffer = backend.device.createBuffer({
      label: this.attribute.name,
      size: this.size * Float32Array.BYTES_PER_ELEMENT,
      usage: STORAGE | VERTEX | COPY_SRC | COPY_DST, // as createStorageAttribute in WebGPUBackend.js
    })
  }

  // Frees the GPU memory right away: the garbage collector only knows the small JS objects.
  // If the page is shown again, the buffer is created again
  dispose() {
    this.attribute.dispose()
    // not rendered yet: three.js doesn't know the attribute
    const data = this.backend?.get(this.attribute)
    data?.buffer?.destroy()
    if (data) data.buffer = undefined
  }
}
