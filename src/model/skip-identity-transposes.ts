import * as tf from "@tensorflow/tfjs"

// tfjs-layers' dot() (Dense on sequences [batch, steps, features]) "transposes" the 2D kernel with perm [0, 1]
// before each matMul, and the backends copy the whole kernel for it. LFM2.5 autocomplete (WebGPU): 88 kernel
// copies per token, half of the GPU time (50 → 25ms)
// The Transpose kernel returns its input instead (as Identity: same data) if the order of the axes stays the same
export function skipIdentityTransposes(backendName: string) {
  const transpose = tf.getKernel(tf.Transpose, backendName)
  const identity = tf.getKernel(tf.Identity, backendName)
  // already patched: a marker on the function, the kernel registry is global (e.g. tfjs loaded twice)
  if (!transpose || !identity || SKIPS_IDENTITY in transpose.kernelFunc) return
  const kernelFunc: tf.KernelFunc = (params) => {
    const { perm } = params.attrs as unknown as tf.TransposeAttrs
    const isIdentity = perm.every((axis, i) => axis === i)
    return (isIdentity ? identity : transpose).kernelFunc(params)
  }
  tf.unregisterKernel(tf.Transpose, backendName)
  tf.registerKernel({
    ...transpose,
    kernelFunc: Object.assign(kernelFunc, { [SKIPS_IDENTITY]: true }),
  })
}

const SKIPS_IDENTITY = "skipsIdentityTransposes"
