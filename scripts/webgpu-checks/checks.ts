import * as tf from "@tensorflow/tfjs"
import { GROUP_SIZE, unpackWeight, type QuantizedWeight } from "@/model/packed/format"
import { isPacked, makePackedTensor, packedStats } from "@/model/packed/packed"
import { MATMUL_CONFIG } from "@/model/packed/programs"
import { hasShaderF16 } from "@/model/packed/shader-f16"
import { ReversibleEmbedding } from "@/model/layers/reversible-embedding"
import type { CachedKeysValues } from "@/model/layers/multi-head-attention"
import { RotaryGroupQueryAttention } from "@/model/layers/rotary-group-query-attention"
import { WebGPUBackend } from "@tensorflow/tfjs-backend-webgpu"
import { canFuseRmsNorm, canFuseRope, fusedRope } from "@/model/layers/fused"
import { rmsNormalize, rmsNormalizeOps } from "@/model/layers/rms-normalization"
import { applyRopeOps } from "@/model/layers/rotary-group-query-attention"

// Packed 4-bit weights on real WebGPU (the Node tests have no WebGPU): the programs against float64 references,
// unchanged layers (tfjs Dense, ReversibleEmbedding, RotaryGroupQueryAttention) with packed vs float32 weights,
// fast paths (no fallbacks for one token), reads, gradients, moving to the CPU backend, leaks, the fused RMSNorm
// and RoPE programs (also: a single program each); speed per token

export type Log = (line: string) => void

interface Result {
  passed: number
  failed: string[]
}

// ---------------------------------------------------------------------------------------------------------------
// helpers

// random 4-bit weight [rows, cols] (torch layout)
export function randomWeight(rows: number, cols: number, transposed: boolean): QuantizedWeight {
  const numGroups = (rows * cols) / GROUP_SIZE
  const scales = Float32Array.from({ length: numGroups }, () => (Math.random() + 0.1) * 0.01)
  return {
    words: Uint32Array.from({ length: (rows * cols) / 8 }, () => Math.random() * 2 ** 32),
    scales,
    biases: scales.map((scale) => -scale * (6 + 3 * Math.random())),
    rows,
    cols,
    transposed,
  }
}

const getShape = ({ rows, cols, transposed }: QuantizedWeight) =>
  transposed ? [cols, rows] : [rows, cols]

// the same weight packed and as float32
function makePair(rows: number, cols: number, transposed: boolean, shape?: number[]) {
  const weight = randomWeight(rows, cols, transposed)
  const logical = unpackWeight(weight)
  const logicalShape = shape ?? getShape(weight)
  const packed = makePackedTensor(weight, logicalShape)
  return { packed, f32: tf.tensor(logical, logicalShape), logical }
}

const sumCounts = (counts: Record<string, number>) =>
  Object.values(counts).reduce((a, b) => a + b, 0)
const snapshot = () => ({ fast: { ...packedStats.fast }, fallback: { ...packedStats.fallback } })

const diffCounts = (now: Record<string, number>, prev: Record<string, number>) =>
  Object.fromEntries(
    Object.entries(now)
      .map(([k, v]) => [k, v - (prev[k] ?? 0)] as const)
      .filter(([, v]) => v),
  )

const countsSince = (before: ReturnType<typeof snapshot>) => ({
  fast: diffCounts(packedStats.fast, before.fast),
  fallback: diffCounts(packedStats.fallback, before.fallback),
})

const formatCounts = (counts: Record<string, number>) =>
  Object.entries(counts)
    .map(([k, v]) => `${k} ${v}`)
    .join(", ") || "-"

// GPU programs of f: counts the calls of the backend's recordAndSubmit (internal) meanwhile, undefined if there is
// none (other tfjs version)
async function programsOf(f: () => tf.Tensor) {
  const proto = WebGPUBackend.prototype as unknown as Record<string, unknown>
  const original = proto.recordAndSubmit
  if (typeof original !== "function") return undefined
  let count = 0
  proto.recordAndSubmit = function (this: WebGPUBackend, ...args: unknown[]) {
    count++
    return original.apply(this, args)
  }
  try {
    const out = f()
    await out.data()
    out.dispose()
  } finally {
    proto.recordAndSubmit = original
  }
  return count
}

export async function maxRelDiff(a: tf.Tensor, b: tf.Tensor | ArrayLike<number>) {
  const x = await a.data()
  const y = b instanceof tf.Tensor ? await b.data() : b
  if (x.length !== y.length) return Infinity
  let [maxDiff, maxAbs] = [0, 0]
  for (let i = 0; i < x.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(x[i] - y[i]))
    maxAbs = Math.max(maxAbs, Math.abs(y[i]))
  }
  return maxDiff / (maxAbs || 1)
}

// memory after the GPU queue is flushed (buffers in use are released at the next submit)
async function settledMemory() {
  const t = tf.zeros([1])
  await t.data()
  t.dispose()
  const m = tf.memory() as tf.MemoryInfo & { numBytesInGPU?: number }
  return { tensors: m.numTensors, gpuBytes: m.numBytesInGPU ?? 0 }
}

// creates the weights of a layer (random initial values)
const build = (layer: tf.layers.Layer, input: () => tf.Tensor) =>
  tf.tidy(() => void layer.apply(input()))

const apply = (layer: tf.layers.Layer, x: tf.Tensor) => () => layer.apply(x) as tf.Tensor

const grad = (layer: tf.layers.Layer) =>
  tf.grad((x: tf.Tensor) => (layer.apply(x) as tf.Tensor).square().sum())

// ---------------------------------------------------------------------------------------------------------------

const F16_TOLERANCE = 3e-3 // about 3 times the rounding errors of these random weights

export async function runChecks(log: Log): Promise<Result> {
  const result: Result = { passed: 0, failed: [] }

  // packed path vs reference; noFallbacks: only fast paths
  async function check(
    name: string,
    packed: () => tf.Tensor,
    reference: () => tf.Tensor | ArrayLike<number>,
    { noFallbacks = false, tolerance = 1e-5 } = {},
  ) {
    const before = snapshot()
    const p = tf.tidy(packed) // tidy: e.g. tensors from array arguments
    const counts = countsSince(before)
    const ref = tf.tidy(() => {
      const r = reference()
      return r instanceof tf.Tensor ? r : tf.tensor(Array.from(r))
    })
    const diff = await maxRelDiff(p, ref)
    const shape = p.shape
    tf.dispose([p, ref])
    // leaks of the packed path, incl. the backend's unpacked copies (not seen by the engine)
    const m0 = await settledMemory()
    for (let i = 0; i < 3; i++) {
      const t = tf.tidy(packed)
      await t.data()
      t.dispose()
    }
    const m1 = await settledMemory()
    const leak = m1.tensors - m0.tensors || m1.gpuBytes - m0.gpuBytes
    const problems = [
      diff > tolerance && `rel. diff ${diff.toExponential(1)}`,
      noFallbacks && sumCounts(counts.fallback) && "unexpected fallbacks",
      leak && `leak: ${m1.tensors - m0.tensors} tensors, ${m1.gpuBytes - m0.gpuBytes} GPU bytes`,
    ].filter(Boolean)
    const ok = !problems.length
    if (ok) result.passed++
    else result.failed.push(name)
    const info = `[${shape}] rel. diff ${diff.toExponential(1)}, fast: ${formatCounts(counts.fast)}, fallback: ${formatCounts(counts.fallback)}`
    log(`  ${ok ? "ok  " : "FAIL"} ${name}: ${info}${ok ? "" : ` (${problems.join(", ")})`}`)
  }

  // matrix products of several tokens: with 32-bit and (if the GPU has them) 16-bit floats
  async function checkMatMul(
    name: string,
    packed: () => tf.Tensor,
    reference: () => tf.Tensor | ArrayLike<number>,
  ) {
    const { useF16 } = MATMUL_CONFIG
    const hasF16 = hasShaderF16((tf.backend() as WebGPUBackend).device)
    try {
      MATMUL_CONFIG.useF16 = false
      await check(name, packed, reference, { noFallbacks: true })
      MATMUL_CONFIG.useF16 = true
      const options = { noFallbacks: true, tolerance: F16_TOLERANCE }
      if (hasF16) await check(`${name}, f16`, packed, reference, options)
      else log(`  skipped ${name}, f16: not supported by the GPU`)
    } finally {
      MATMUL_CONFIG.useF16 = useF16
    }
  }

  const memBefore = tf.memory()

  // --- programs vs float64 references (realistic shapes, through tf ops and the wrapped kernels)
  log("[matrix-vector product vs float64]")
  for (const [k, n] of [
    [1024, 4608],
    [4608, 1024],
    [1024, 65536],
    // LFM3-1.7B
    [2048, 7680],
    [7680, 2048],
    [2048, 16], // gate per attention head
    [2048, 128000],
  ]) {
    const isLogits = n > 16384 // embeddings [vocab, hidden] as logits: x · E^T
    const weight = randomWeight(n, k, !isLogits)
    const logical = unpackWeight(weight)
    const w = makePackedTensor(weight, getShape(weight))
    const xData = Float32Array.from({ length: k }, () => Math.random() * 4 - 2)
    const ref = new Float64Array(n)
    for (let r = 0; r < n; r++) {
      let s = 0
      for (let c = 0; c < k; c++)
        s += (isLogits ? logical[r * k + c] : logical[c * n + r]) * xData[c]
      ref[r] = s
    }
    const x = tf.tensor2d(xData, [1, k])
    const product = () => (isLogits ? tf.matMul(x, w, false, true) : tf.matMul(x, w))
    await check(`${k} → ${n}${isLogits ? " (logits)" : ""}`, product, () => ref, {
      noFallbacks: true,
    })
    tf.dispose([w, x])
  }

  // --- Dense: kernel [K, N], storage = torch [N, K] (transposed)
  const [K, N] = [1024, 4608]
  const w = makePair(N, K, true)
  log(
    `[Dense ${K} → ${N}] packed: ${isPacked(w.packed)}, dtype ${w.packed.dtype}, shape [${w.packed.shape}]`,
  )
  await check(
    "dataSync = logical values",
    () => tf.tensor(w.packed.dataSync()),
    () => w.logical,
    { tolerance: 1e-6 },
  )
  await check(
    "data = logical values",
    () => w.packed.clone(),
    () => w.logical,
    { tolerance: 1e-6 },
  )
  const dense = tf.layers.dense({ units: N, useBias: false })
  const denseRef = tf.layers.dense({ units: N, useBias: false })
  build(dense, () => tf.zeros([1, 1, K]))
  build(denseRef, () => tf.zeros([1, 1, K]))
  dense.setWeights([w.packed])
  denseRef.setWeights([w.f32])
  const x1 = tf.randomNormal([1, 1, K])
  const x7 = tf.randomNormal([1, 7, K])
  await check("1 token", apply(dense, x1), apply(denseRef, x1), { noFallbacks: true })
  await checkMatMul("7 tokens", apply(dense, x7), apply(denseRef, x7))
  const x128 = tf.randomNormal([1, 128, K])
  await checkMatMul("128 tokens", apply(dense, x128), apply(denseRef, x128))
  await check(
    "tf.add(kernel, 1)",
    () => tf.add(w.packed, 1),
    () => tf.add(w.f32, 1),
  )
  await check(
    "weights of neuron 5 (as getNeuronWeights)",
    () => tf.gather(dense.getWeights()[0], [5], 1),
    () => tf.gather(w.f32, [5], 1),
  )
  await check(
    "gradient w.r.t. the input",
    () => grad(dense)(x1),
    () => grad(denseRef)(x1),
  )
  const bias = tf.randomNormal([N])
  const denseB = tf.layers.dense({ units: N, activation: "relu" })
  const denseBRef = tf.layers.dense({ units: N, activation: "relu" })
  build(denseB, () => tf.zeros([1, 1, K]))
  build(denseBRef, () => tf.zeros([1, 1, K]))
  denseB.setWeights([w.packed, bias])
  denseBRef.setWeights([w.f32, bias])
  await check("bias + relu, 1 token (fallback)", apply(denseB, x1), apply(denseBRef, x1))

  // --- ReversibleEmbedding: [vocab, hidden], storage = torch [vocab, hidden] (not transposed)
  const [V, H] = [8192, 512]
  const e = makePair(V, H, false)
  const emb = ReversibleEmbedding.constructorFunc({ inputDim: V, outputDim: H }) as tf.layers.Layer
  const embRef = ReversibleEmbedding.constructorFunc({
    inputDim: V,
    outputDim: H,
  }) as tf.layers.Layer
  const ids = tf.tensor2d([[0, 5, V - 1, 42]], [1, 4], "int32")
  build(emb, () => ids)
  build(embRef, () => ids)
  emb.setWeights([e.packed])
  embRef.setWeights([e.f32])
  log(`[ReversibleEmbedding ${V} × ${H}]`)
  await check("lookup", apply(emb, ids), apply(embRef, ids), { noFallbacks: true, tolerance: 1e-6 })
  const h1 = tf.randomNormal([1, 1, H])
  const h3 = tf.randomNormal([1, 3, H])
  await check("logits, 1 token", apply(emb, h1), apply(embRef, h1), { noFallbacks: true })
  await checkMatMul("logits, 3 tokens", apply(emb, h3), apply(embRef, h3))

  // --- RotaryGroupQueryAttention: kernels [dim, heads, headDim] / [heads, headDim, dim] from torch [out, in]
  const [dim, nq, nkv, hd] = [512, 8, 4, 64]
  const args = { headDim: hd, numQueryHeads: nq, numKeyValueHeads: nkv, qkNormEpsilon: 1e-5 }
  const att = RotaryGroupQueryAttention.constructorFunc(args) as tf.layers.Layer
  const attRef = RotaryGroupQueryAttention.constructorFunc(args) as tf.layers.Layer
  const xa = tf.randomNormal([1, 5, dim])
  build(att, () => xa)
  build(attRef, () => xa)
  const q = makePair(nq * hd, dim, true, [dim, nq, hd])
  const k = makePair(nkv * hd, dim, true, [dim, nkv, hd])
  const v = makePair(nkv * hd, dim, true, [dim, nkv, hd])
  const o = makePair(dim, nq * hd, true, [nq, hd, dim])
  const norms = [tf.randomUniform([hd], 0.5, 1.5), tf.randomUniform([hd], 0.5, 1.5)]
  att.setWeights([q.packed, k.packed, v.packed, o.packed, ...norms])
  attRef.setWeights([q.f32, k.f32, v.f32, o.f32, ...norms])
  log(`[RotaryGroupQueryAttention dim ${dim}, ${nq}/${nkv} heads]`)
  await checkMatMul("5 tokens", apply(att, xa), apply(attRef, xa))
  type Cached = { attendWithCache: (x: tf.Tensor) => Record<"output" | "key" | "value", tf.Tensor> }
  const xa1 = tf.randomNormal([1, 1, dim])
  const attend = (layer: tf.layers.Layer) => () => {
    const { output, key, value } = (layer as unknown as Cached).attendWithCache(xa1)
    tf.dispose([key, value])
    return output
  }
  await check("1 token (KV cache)", attend(att), attend(attRef), { noFallbacks: true })

  // --- with the options of LFM3: gate per head, partial RoPE, sliding window (shorter than the 7 tokens)
  const lfm3Args = { ...args, useHeadGate: true, ropePartialFactor: 0.5, slidingWindow: 4 }
  const att3 = RotaryGroupQueryAttention.constructorFunc(lfm3Args) as tf.layers.Layer
  const att3Ref = RotaryGroupQueryAttention.constructorFunc(lfm3Args) as tf.layers.Layer
  const xa7 = tf.randomNormal([1, 7, dim])
  for (const layer of [att3, att3Ref]) {
    tf.tidy(
      () => void layer.apply(tf.input({ shape: [7, dim] }), { useCausalMask: true }), // builds the weights
    )
  }
  const g = makePair(nq, dim, true)
  att3.setWeights([q.packed, k.packed, v.packed, o.packed, ...norms, g.packed])
  att3Ref.setWeights([q.f32, k.f32, v.f32, o.f32, ...norms, g.f32])
  log("[RotaryGroupQueryAttention with the options of LFM3]")
  await checkMatMul("7 tokens", apply(att3, xa7), apply(att3Ref, xa7))
  // prompt of 5 tokens, then one by one: the cache is cut to the window
  const attendStepwise = (layer: tf.layers.Layer) => () => {
    const { attendWithCache } = layer as unknown as {
      attendWithCache: (
        x: tf.Tensor,
        cached?: CachedKeysValues,
      ) => CachedKeysValues & {
        output: tf.Tensor
      }
    }
    const first = attendWithCache.call(layer, xa7.slice([0, 0], [1, 5]))
    const second = attendWithCache.call(layer, xa7.slice([0, 5], [1, 1]), first)
    const third = attendWithCache.call(layer, xa7.slice([0, 6], [1, 1]), second)
    return tf.concat([first.output, second.output, third.output], 1)
  }
  await checkMatMul("5 + 1 + 1 tokens (KV cache)", attendStepwise(att3), apply(att3Ref, xa7))

  // --- moving to the CPU backend and back (e.g. a backend switch for training)
  log("[backends]")
  await tf.setBackend("cpu")
  const xCpu = tf.randomNormal([1, K])
  await check(
    "CPU: matMul with the moved kernel",
    () => tf.matMul(xCpu, w.packed),
    () => tf.matMul(xCpu, w.f32),
  )
  await tf.setBackend("webgpu")
  await check(
    "WebGPU again (plain float32)",
    () => tf.matMul(xCpu, w.packed),
    () => tf.matMul(xCpu, w.f32),
  )
  log(`  packed after moving back: ${isPacked(w.packed)}`)

  // --- fused programs (src/model/layers/fused.ts) vs the tfjs ops: LFM3 (hidden 2048, qk-norm 128), LFM2.5 (1024),
  // other sizes (not a multiple of the threads of a workgroup, fewer vec4s than threads), gradients
  log("[fused RMSNorm and RoPE vs tfjs ops]")
  const epsilon = 1e-5
  for (const shape of [
    [1, 1, 2048],
    [1, 7, 2048],
    [1, 300, 1024],
    [1, 7, 16, 128],
    [1, 1, 4, 128],
    [2, 3, 1536],
    [1, 5, 12],
  ]) {
    const x = tf.randomNormal(shape)
    const scale = tf.randomNormal([shape.at(-1)!])
    if (!canFuseRmsNorm(x, scale)) log(`  FAIL not fused: [${shape}]`)
    await check(
      `RMSNorm [${shape}]`,
      () => rmsNormalize(x, scale, epsilon),
      () => rmsNormalizeOps(x, scale, epsilon),
    )
    tf.dispose([x, scale])
  }
  {
    const x = tf.randomNormal([1, 7, 2048])
    const scale = tf.randomNormal([2048])
    const weights = tf.randomNormal([1, 7, 2048])
    const grads = (norm: typeof rmsNormalize) => () =>
      tf.concat(
        tf
          .grads((a: tf.Tensor, s: tf.Tensor) => norm(a, s, epsilon).mul(weights).sum())([x, scale])
          .map((t) => t.flatten()),
      )
    await check("RMSNorm gradients", grads(rmsNormalize), grads(rmsNormalizeOps), {
      tolerance: 1e-4,
    })
    tf.dispose([x, scale, weights])
  }
  const numPositions = 64
  const angles = tf.randomUniform([numPositions, 128], 0, 6)
  const [cosTable, sinTable] = [angles.cos(), angles.sin()]
  for (const [shape, offset] of [
    [[1, 1, 16, 128], 37],
    [[1, 1, 4, 128], 63],
    [[1, 7, 16, 128], 0],
    [[1, 7, 4, 128], 20],
  ] as [number[], number][]) {
    const x = tf.randomNormal(shape)
    if (!canFuseRope(x, cosTable)) log(`  FAIL not fused: [${shape}]`)
    const slice = (t: tf.Tensor) => t.slice([offset, 0], [shape[1], -1])
    await check(
      `RoPE [${shape}] at ${offset}`,
      () => fusedRope(x, cosTable, sinTable, offset),
      () => applyRopeOps(x, slice(cosTable), slice(sinTable)),
    )
    if (shape[1] === 7) {
      const weights = tf.randomNormal(shape)
      const gradOf = (f: (a: tf.Tensor) => tf.Tensor) => () =>
        tf.grad((a: tf.Tensor) => f(a).mul(weights).sum())(x)
      await check(
        `RoPE gradient [${shape}]`,
        gradOf((a) => fusedRope(a, cosTable, sinTable, offset)),
        gradOf((a) => applyRopeOps(a, slice(cosTable), slice(sinTable))),
      )
      weights.dispose()
    }
    x.dispose()
  }
  // a single program each
  {
    const x = tf.randomNormal([1, 1, 16, 128])
    const scale = tf.randomNormal([128])
    const counts = [
      await programsOf(() => rmsNormalize(x, scale, epsilon)),
      await programsOf(() => fusedRope(x, cosTable, sinTable, 5)),
      await programsOf(() => rmsNormalizeOps(x, scale, epsilon)),
    ]
    const isSingle = counts[0] === 1 && counts[1] === 1
    if (isSingle) result.passed++
    else result.failed.push("fused programs")
    log(
      `  ${isSingle ? "ok  " : "FAIL"} programs: RMSNorm ${counts[0]} (ops: ${counts[2]}), RoPE ${counts[1]}`,
    )
    tf.dispose([x, scale])
  }
  tf.dispose([angles, cosTable, sinTable])

  // --- cleanup
  tf.dispose([
    w.packed,
    w.f32,
    e.packed,
    e.f32,
    q.packed,
    q.f32,
    k.packed,
    k.f32,
    v.packed,
    v.f32,
    o.packed,
    o.f32,
    g.packed,
    g.f32,
  ])
  tf.dispose([x1, x7, x128, bias, ids, h1, h3, xa, xa1, xa7, xCpu, ...norms])
  for (const layer of [dense, denseRef, denseB, denseBRef, emb, embRef, att, attRef, att3, att3Ref])
    layer.dispose()
  const memAfter = tf.memory()
  const leaked = memAfter.numTensors - memBefore.numTensors
  if (leaked) result.failed.push("tensors left after the checks")
  else result.passed++
  log(
    `[memory] ${leaked ? "FAIL" : "ok  "} tensors after the checks: ${memBefore.numTensors} → ${memAfter.numTensors}`,
  )
  return result
}

// ---------------------------------------------------------------------------------------------------------------
// speed: the matrix products of LFM2.5-350M for 1 token (with the KV cache) and for a part of a long prompt

const LFM2 = { blocks: "ccAccAccAcAcAcAc", hidden: 1024, ff: 4608, kv: 512, vocab: 65536 }

export async function measureSpeed(log: Log) {
  const { blocks, hidden: h, ff, kv, vocab } = LFM2
  const shapes: [number, number][] = [] // [K, N]
  for (const b of blocks) {
    if (b === "c") shapes.push([h, h], [h, h], [h, h], [h, h])
    else shapes.push([h, h], [h, kv], [h, kv], [h, h])
    shapes.push([h, ff], [h, ff], [ff, h])
  }
  for (const variant of ["float32", "4-bit"]) {
    // the values don't matter for the speed
    const makeWeight = (k: number, n: number, transposed: boolean) => {
      const shape = transposed ? [k, n] : [n, k]
      if (variant === "float32") return tf.fill(shape, 0.01)
      const size = (n * k) / GROUP_SIZE
      const params = new Float32Array(size).fill(0.01)
      const words = new Uint32Array((n * k) / 8).fill(0x12345678)
      const weight = { words, scales: params, biases: params, rows: n, cols: k, transposed }
      return makePackedTensor(weight, shape)
    }
    const weights = shapes.map(([k, n]) => makeWeight(k, n, true))
    const embeddings = makeWeight(h, vocab, false)
    for (const numTokens of [1, 4, 32, 128]) {
      const xs = new Map([h, ff].map((k) => [k, tf.randomNormal([numTokens, k])]))
      const run = async () => {
        const start = performance.now()
        const last = tf.tidy(() => {
          for (const [i, [k]] of shapes.entries()) tf.matMul(xs.get(k)!, weights[i])
          const logits = tf.matMul(xs.get(h)!, embeddings, false, true)
          return logits.slice([numTokens - 1, 0], [1, vocab])
        })
        await last.data() // to the CPU for sampling
        last.dispose()
        return performance.now() - start
      }
      for (let i = 0; i < 3; i++) await run() // warmup
      const before = snapshot()
      const times: number[] = []
      for (let i = 0; i < (numTokens === 1 ? 20 : 5); i++) times.push(await run())
      const fallbacks = sumCounts(countsSince(before).fallback)
      const median = times.toSorted((a, b) => a - b)[Math.floor(times.length / 2)]
      log(
        `  ${variant.padEnd(8)} ${String(numTokens).padStart(3)} tokens: ${median.toFixed(1)} ms (fallbacks: ${fallbacks})`,
      )
      tf.dispose([...xs.values()])
    }
    tf.dispose([...weights, embeddings])
  }
}
