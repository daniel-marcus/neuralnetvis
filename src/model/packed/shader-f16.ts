import * as tf from "@tensorflow/tfjs"

// 16-bit floats in WebGPU shaders (optional feature "shader-f16"): tfjs doesn't request it for its device, and its
// shaders can't have directives (they have to be at the top, before tfjs' prelude)

const F16 = "shader-f16"
const ENABLED = Symbol.for("neuralnetvis.shaderF16")

type Factory = (() => unknown) & { [ENABLED]?: true }

// call before the WebGPU backend is initialized. Programs with f16 only if hasShaderF16(device)
export function enableShaderF16() {
  const entry = tf.engine().registryFactory.webgpu as { factory: Factory } | undefined
  if (!entry || entry.factory[ENABLED]) return
  const { factory } = entry
  const withF16 = async () => {
    // only while tfjs creates its device
    const { requestDevice } = GPUAdapter.prototype
    GPUAdapter.prototype.requestDevice = async function (descriptor = {}) {
      if (!this.features.has(F16)) return requestDevice.call(this, descriptor)
      const requiredFeatures = [...(descriptor.requiredFeatures ?? []), F16 as GPUFeatureName]
      const device = await requestDevice.call(this, { ...descriptor, requiredFeatures })
      addDirectives(device)
      return device
    }
    try {
      return await factory()
    } finally {
      GPUAdapter.prototype.requestDevice = requestDevice
    }
  }
  entry.factory = Object.assign(withF16, { [ENABLED]: true as const })
}

function addDirectives(device: GPUDevice) {
  const createShaderModule = device.createShaderModule.bind(device)
  device.createShaderModule = (descriptor) => {
    const usesF16 = /\bf16\b/.test(descriptor.code)
    const code = usesF16 ? `enable f16;\n${descriptor.code}` : descriptor.code
    return createShaderModule({ ...descriptor, code })
  }
}

export const hasShaderF16 = (device: GPUDevice) => device.features.has(F16)
