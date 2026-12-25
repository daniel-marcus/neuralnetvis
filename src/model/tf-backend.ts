import { useEffect } from "react"
import * as tf from "@tensorflow/tfjs"
import "@tensorflow/tfjs-backend-webgpu"
import "@tensorflow/tfjs-backend-wasm"
import { setWasmPaths } from "@tensorflow/tfjs-backend-wasm"
import { getModel, useGlobalStore } from "@/store"
import { skipIdentityTransposes } from "./skip-identity-transposes"
import { registerPackedKernels } from "./packed/packed"
import { enableShaderF16 } from "./packed/shader-f16"

setWasmPaths("/wasm/")

// WebGPU: small ops with CPU inputs (e.g. the token ids) would run on the CPU, mixing CPU and GPU tensors slows
// down the forward pass (TinyStories autocomplete: 13.5 → 22 tokens/s)
tf.env().set("WEBGPU_CPU_FORWARD", false)

// WebGPU: submit the commands after 60 programs (default: 15), fewer submits per token. Not much higher: the GPU
// would wait for the first ones
tf.env().set("WEBGPU_DEFERRED_SUBMIT_BATCH_SIZE", 60)

for (const backend of getAvailableBackends()) skipIdentityTransposes(backend)
registerPackedKernels() // 4-bit weights (WebGPU)
enableShaderF16() // for their matrix products

export type Backend = "webgpu" | "wasm" | "webgl" | "cpu"

const DEFAULT_BACKEND: Backend = "webgpu"
const FALLBACK_BACKEND: Backend = "wasm"

export function useTfBackend() {
  const backendReady = useGlobalStore((s) => s.backendReady)
  useEffect(() => {
    async function checkReady() {
      await setBackend(DEFAULT_BACKEND)
      useGlobalStore.setState({ backendReady: true })
    }
    checkReady()
  }, [])
  return backendReady
}

export async function setBackend(
  backend: Backend = DEFAULT_BACKEND,
  fallback: Backend = FALLBACK_BACKEND,
) {
  const success = getAvailableBackends().includes(backend)
    ? await tf.setBackend(backend)
    : await tf.setBackend(fallback)
  if (!success) {
    console.warn(`Failed to set backend: ${backend}`)
    // e.g. no GPU adapter: initializes the next best one, until then getBackend() would return the failed one
    await tf.ready()
  }
  return success
}

export function getAvailableBackends() {
  // sort backends by priority: [webgpu, webgl, wasm, cpu]
  return Object.entries(tf.engine().registryFactory)
    .toSorted(([, a], [, b]) => b.priority - a.priority)
    .map(([name]) => name as Backend)
}

export async function backendForTraining() {
  const backends = getAvailableBackends()
  const model = getModel()
  const scene = useGlobalStore.getState().scene
  const silent = scene.getState().trainConfig.silent
  const totalSamples = scene.getState().totalSamples()
  if (silent && backends.includes("webgpu") && totalSamples > 1000) {
    await setBackend("webgpu") // fastest for silent, only in Chrome
  } else if (model?.layers.find((l) => l.getClassName() === "Conv2D")) {
    await setBackend("webgl") // Conv2D is not yet supported by wasm
  }
}
