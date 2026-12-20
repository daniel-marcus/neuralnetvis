import * as tf from "@tensorflow/tfjs"
import { WebGPUBackend } from "@tensorflow/tfjs-backend-webgpu"
import { getPackedBytes, packWeight, type QuantizedWeight } from "./format"
import { runGatherRows, runMatMul, runUnpack, type Storage } from "./programs"

/**
 * Packed 4-bit weights (WebGPU): ordinary float32 tensors for tfjs and the layers (e.g. a Dense kernel [in, out]),
 * but the GPU buffer holds the 4-bit values of the checkpoint with their scales and biases (see format.ts): ~1/7
 * of the memory. The engine sees the logical float32 tensor, the backend stores what is really in the buffer.
 * - wrapped kernels (all of the WebGPU backend): fast paths for matrix products and the embedding lookup, the
 *   other kernels get unpacked float32 copies of their packed inputs (correct, but slower and with more memory)
 * - reads (dataSync, data, dataToGPU, moving to another backend) return the logical float32 values
 * Layers, gradients (w.r.t. the inputs) and the weight inspector work unchanged.
 * Depends on internals of tfjs: run `pnpm test:webgpu` after updates
 */

export interface PackedInfo {
  rows: number // storage: 4-bit [rows, cols]
  cols: number
  transposed: boolean // logical values (row-major) = storage transposed [cols, rows], e.g. Dense kernels [in, out]
  numWords: number // int32 values in the buffer
  shape: number[] // logical shape at creation
}

// shared by all copies of this module (e.g. loaded twice), the kernel registry is global as well
const REGISTRY_KEY = Symbol.for("neuralnetvis.packedWeights")
const packedInfos: WeakMap<tf.DataId, PackedInfo> = ((
  globalThis as { [REGISTRY_KEY]?: WeakMap<tf.DataId, PackedInfo> }
)[REGISTRY_KEY] ??= new WeakMap())

// kernel calls with packed inputs per kernel name, e.g. to check that a token runs without fallbacks
export const packedStats = {
  fast: {} as Record<string, number>,
  fallback: {} as Record<string, number>,
}
const count = (kind: keyof typeof packedStats, name: string) =>
  void (packedStats[kind][name] = (packedStats[kind][name] ?? 0) + 1)

export const isPacked = (t: tf.TensorInfo) => packedInfos.has(t.dataId)

// model.save() would unpack all weights to float32 at once (LFM3: 7 GB)
export const hasPackedWeights = (model: tf.LayersModel) =>
  model.weights.some((w) => isPacked(w.read()))

export const canUsePackedWeights = () => tf.getBackend() === "webgpu" && isRegistered()

type GpuLimits = Pick<GPUSupportedLimits, "maxStorageBufferBindingSize" | "maxBufferSize">

// throws if a weight is too large for a buffer. tfjs requests the maximum of the GPU, which may be as low as WebGPU's
// default (128 MiB per binding)
export function assertFitsGpu(
  shapes: number[][],
  limits: GpuLimits = (tf.backend() as WebGPUBackend).device.limits,
) {
  const bytes = Math.max(...shapes.map((shape) => getPackedBytes(product(shape))))
  const maxBytes = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)
  if (bytes <= maxBytes) return
  const [size, max] = [bytes, maxBytes].map((n) => `${Math.round(n / 1e6)} MB`)
  throw new Error(`The model is too large for this GPU: a weight has ${size}, the limit is ${max}`)
}

// a float32 tensor (logical shape) with packed storage, uploaded right away: no copy is left on the CPU
export function makePackedTensor(weight: QuantizedWeight, shape: number[]) {
  const { rows, cols, transposed } = weight
  if (product(shape) !== rows * cols) {
    throw new Error(`4-bit weight [${rows}, ${cols}] doesn't match the shape [${shape}]`)
  }
  const backend = tf.backend()
  if (!(backend instanceof WebGPUBackend)) throw new Error("4-bit weights need WebGPU")
  assertFitsGpu([shape], backend.device.limits)
  const words = packWeight(weight)
  const dataId = backend.write(words, [words.length], "int32")
  backend.uploadToGPU(dataId)
  packedInfos.set(dataId, { rows, cols, transposed, numWords: words.length, shape })
  return tf.engine().makeTensorFromDataId(dataId, shape, "float32", backend)
}

// ---------------------------------------------------------------------------------------------------------------
// fast paths

const product = (dims: number[]) => dims.reduce((a, b) => a * b, 1)

// a [..., T, K] · op(b) with op(b) [K, N] = storage^T, i.e. the outputs are the rows of the storage (Dense and
// attention kernels: b, embeddings as logits: b^T)
export function canMatMul(
  aShape: number[],
  bShape: number[],
  transposeA: boolean,
  transposeB: boolean,
  { rows, cols, transposed }: PackedInfo,
) {
  const [k, n] = transposeB ? [bShape.at(-1), bShape.at(-2)] : [bShape.at(-2), bShape.at(-1)]
  return (
    !transposeA &&
    transposeB !== transposed &&
    n === rows &&
    k === cols &&
    aShape.at(-1) === cols &&
    product(bShape.slice(0, -2)) === 1
  )
}

// embedding lookup: rows of the storage
export function canGatherRows(xShape: number[], axis: number, batchDims: number, info: PackedInfo) {
  return (
    !info.transposed &&
    xShape.length === 2 &&
    xShape[0] === info.rows &&
    (axis === 0 || axis === -2) &&
    !batchDims
  )
}

type KernelParams = Parameters<tf.KernelFunc>[0]
type FastPath = (params: KernelParams) => tf.TensorInfo | null

const storageOf = (dataId: tf.DataId, { rows, cols, numWords }: PackedInfo): Storage => ({
  dataId,
  rows,
  cols,
  numWords,
})

const matMul: FastPath = ({ inputs, backend, attrs }) => {
  const { a, b, bias, preluActivationWeights } = inputs as Partial<Record<string, tf.TensorInfo>>
  const { transposeA, transposeB, activation } = attrs as {
    transposeA: boolean
    transposeB: boolean
    activation?: string | null
  }
  const info = b && packedInfos.get(b.dataId)
  if (!a || !b || !info || isPacked(a) || a.dtype !== "float32") return null
  if (bias || preluActivationWeights || (activation && activation !== "linear")) return null
  if (!canMatMul(a.shape, b.shape, transposeA, transposeB, info)) return null
  const numTokens = product(a.shape.slice(0, -1))
  if (!numTokens) return null
  const x = { dataId: a.dataId, shape: [numTokens, info.cols], dtype: a.dtype }
  const batch =
    a.shape.length < b.shape.length ? b.shape.slice(0, b.shape.length - a.shape.length) : []
  const outShape = [...batch, ...a.shape.slice(0, -1), info.rows] // as BatchMatMul: [...batch, T, N]
  return runMatMul(backend as WebGPUBackend, x, storageOf(b.dataId, info), numTokens, outShape)
}

const gather: FastPath = ({ inputs, backend, attrs }) => {
  const { x, indices } = inputs as Record<string, tf.TensorInfo>
  const { axis, batchDims } = attrs as { axis: number; batchDims: number }
  const info = packedInfos.get(x.dataId)
  if (!info || indices.dtype !== "int32" || !canGatherRows(x.shape, axis, batchDims, info)) {
    return null
  }
  return runGatherRows(backend as WebGPUBackend, indices, storageOf(x.dataId, info))
}

// tfjs-layers' dot() "transposes" Dense kernels with perm [0, 1] (see skip-identity-transposes.ts): same data
const transpose: FastPath = (params) => {
  const { perm } = params.attrs as unknown as tf.TransposeAttrs
  if (!perm.every((axis, i) => axis === i)) return null
  return tf.getKernel(tf.Identity, "webgpu")!.kernelFunc(params) as tf.TensorInfo
}

const FAST_PATHS: Record<string, FastPath> = {
  [tf.BatchMatMul]: matMul,
  [tf._FusedMatMul]: matMul,
  [tf.GatherV2]: gather,
  [tf.Transpose]: transpose,
}

// only metadata (the output shares the data): packed outputs
const PASS_THROUGH = new Set<string>([tf.Reshape, tf.Identity])

// ---------------------------------------------------------------------------------------------------------------
// kernels and reads

type Inputs = KernelParams["inputs"]

const hasPacked = (inputs: Inputs) =>
  Object.values(inputs).some((t) => t && isPacked(t as tf.TensorInfo))

function unpack(backend: WebGPUBackend, dataId: tf.DataId, shape: number[]): tf.TensorInfo {
  const info = packedInfos.get(dataId)!
  return runUnpack(backend, storageOf(dataId, info), info.transposed, shape)
}

// the kernel with float32 copies of the packed inputs
function withUnpacked(name: string, params: KernelParams, kernelFunc: tf.KernelFunc) {
  count("fallback", name)
  const backend = params.backend as WebGPUBackend
  const copies: tf.TensorInfo[] = []
  const toFloat32 = (t: tf.TensorInfo) => {
    if (!t || !isPacked(t)) return t
    const copy = unpack(backend, t.dataId, t.shape)
    copies.push(copy)
    return copy
  }
  const inputs = Array.isArray(params.inputs)
    ? (params.inputs as tf.TensorInfo[]).map(toFloat32)
    : Object.fromEntries(
        Object.entries(params.inputs).map(([k, t]) => [k, toFloat32(t as tf.TensorInfo)]),
      )
  try {
    return kernelFunc({ ...params, inputs: inputs as Inputs })
  } finally {
    // outputs that share the data of an input (e.g. Identity) hold their own reference
    for (const t of copies) backend.disposeData(t.dataId)
  }
}

const WRAPPED = "packedWeights"

const isRegistered = () => WRAPPED in (tf.getKernel(tf.BatchMatMul, "webgpu")?.kernelFunc ?? {})

// wraps all kernels of the WebGPU backend (once): only a lookup per input for tensors that are not packed
export function registerPackedKernels() {
  for (const config of tf.getKernelsForBackend("webgpu")) {
    const { kernelName, kernelFunc: original } = config
    if (PASS_THROUGH.has(kernelName) || WRAPPED in original) continue
    const fastPath = FAST_PATHS[kernelName]
    const kernelFunc: tf.KernelFunc = (params) => {
      if (!hasPacked(params.inputs)) return original(params)
      const out = fastPath?.(params)
      if (!out) return withUnpacked(kernelName, params, original)
      count("fast", kernelName)
      return out
    }
    tf.unregisterKernel(kernelName, "webgpu")
    tf.registerKernel({ ...config, kernelFunc: Object.assign(kernelFunc, { [WRAPPED]: true }) })
  }
  patchReads()
}

// f with an unpacked float32 copy of packed data (disposed afterwards, also after an async f)
function withCopy<T>(backend: WebGPUBackend, dataId: tf.DataId, f: (copy: tf.DataId) => T): T {
  const copy = unpack(backend, dataId, packedInfos.get(dataId)!.shape)
  const dispose = () => void backend.disposeData(copy.dataId)
  const result = f(copy.dataId)
  if (result instanceof Promise) result.then(dispose, dispose)
  else dispose()
  return result
}

// reads of packed data return the logical float32 values, from an unpacked copy
function patchReads() {
  const proto = WebGPUBackend.prototype
  if (Object.hasOwn(proto, WRAPPED)) return
  const { readSync, read, readToGPU, disposeData } = proto
  Object.assign(proto, {
    [WRAPPED]: true,
    readSync(this: WebGPUBackend, dataId: tf.DataId) {
      if (!packedInfos.has(dataId)) return readSync.call(this, dataId)
      return withCopy(this, dataId, (copy) => readSync.call(this, copy))
    },
    read(this: WebGPUBackend, dataId: tf.DataId) {
      if (!packedInfos.has(dataId)) return read.call(this, dataId)
      return withCopy(this, dataId, (copy) => read.call(this, copy))
    },
    readToGPU(this: WebGPUBackend, dataId: tf.DataId) {
      if (!packedInfos.has(dataId)) return readToGPU.call(this, dataId)
      return withCopy(this, dataId, (copy) => readToGPU.call(this, copy))
    },
    // also when the data moves to another backend (force): plain float32 values there
    disposeData(this: WebGPUBackend, dataId: tf.DataId, force?: boolean) {
      const isDisposed = disposeData.call(this, dataId, force)
      if (isDisposed) packedInfos.delete(dataId)
      return isDisposed
    },
  })
}
