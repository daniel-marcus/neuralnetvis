import * as tf from "@tensorflow/tfjs"
import type { WebGPUBackend, WebGPUProgram } from "@tensorflow/tfjs-backend-webgpu"
import { getPackedBytes, GROUP_SIZE } from "@/model/packed/format"
import { makePackedTensor, packedStats } from "@/model/packed/packed"
import { MATVEC_CONFIG, runMatMul, type MatVecConfig } from "@/model/packed/programs"
import { maxRelDiff, randomWeight, type Log } from "./checks"

// speed of the 4-bit matrix-vector products of LFM3-1.7B (one token with the KV cache) against the memory bandwidth
// of the GPU: decoding reads every weight once per token, so the bandwidth is the limit
// pnpm test:webgpu matvec (or speed: with the products of LFM2.5-350M)
// Wall times of many products in a row, read once at the end: no timestamp queries (Chrome rounds them)

const MB = 1e6

// the products of a token: 13 conv blocks (b, c, x, out), 11 attention blocks (q, k, v, gate, out), 24 ffns
// (gate, up, down), logits with the embeddings [vocab, hidden]
const GROUPS = [
  { name: "2048 → 2048 (conv, attention q/out)", k: 2048, n: 2048, count: 74 },
  { name: "2048 → 7680 (ffn gate/up)", k: 2048, n: 7680, count: 48 },
  { name: "7680 → 2048 (ffn down)", k: 7680, n: 2048, count: 24 },
  { name: "2048 → 512 (attention k/v)", k: 2048, n: 512, count: 22 },
  { name: "2048 → 16 (attention head gate)", k: 2048, n: 16, count: 11 },
  { name: "2048 → 128000 (logits)", k: 2048, n: 128000, count: 1, isLogits: true },
]

const BLOCKS = "ccAcAcAcAcAcAcAcAcAcAcAc" // c: conv, A: attention

const MAX_KERNELS = 2000 // per measurement
const MIN_BYTES = 1e9 // read per measurement: long enough for wall times

// the values don't matter for the speed, distinct weights: not from the cache
function makeWeight(k: number, n: number, isLogits = false) {
  const numGroups = (n * k) / GROUP_SIZE
  const params = new Float32Array(numGroups).fill(0.01)
  const words = new Uint32Array((n * k) / 8).fill(0x12345678)
  const weight = { words, scales: params, biases: params, rows: n, cols: k, transposed: !isLogits }
  return makePackedTensor(weight, isLogits ? [n, k] : [k, n])
}

const median = (values: number[]) => values.toSorted((a, b) => a - b)[Math.floor(values.length / 2)]

// ms per call of f (sync, returns the last result), median of 3 after a warmup
async function timeRuns(f: () => tf.Tensor, numCalls: number) {
  const once = async () => {
    const start = performance.now()
    const last = tf.tidy(f)
    await last.data()
    last.dispose()
    return (performance.now() - start) / numCalls
  }
  await once() // warmup: pipelines
  return median([await once(), await once(), await once()])
}

// ---------------------------------------------------------------------------------------------------------------
// memory bandwidth: each thread reads every numThreads-th vec4 of a large buffer, as coalesced as possible

const READ_THREADS = 256 * 1024
const READ_WORKGROUP = 256

class ReadProgram implements WebGPUProgram {
  variableNames = ["X"]
  variableComponents = [4]
  outputShape = [READ_THREADS]
  shaderKey = "readBandwidth"
  dispatchLayout = { x: [0] }
  dispatch: [number, number, number] = [READ_THREADS / READ_WORKGROUP, 1, 1]
  workgroupSize: [number, number, number] = [READ_WORKGROUP, 1, 1]
  uniforms = "numVecs : i32,"

  getUserCode() {
    return `
      fn main(index : i32) {
        let wg = i32(workgroupId.z * numWorkgroups.x * numWorkgroups.y + workgroupId.y * numWorkgroups.x + workgroupId.x);
        let thread = wg * ${READ_WORKGROUP} + i32(localIndex);
        var acc = vec4<i32>(0);
        for (var i = thread; i < uniforms.numVecs; i = i + ${READ_THREADS}) {
          acc = acc ^ X[i];
        }
        result[thread] = f32(acc.x ^ acc.y ^ acc.z ^ acc.w); // so that the reads are not skipped
      }
    `
  }
}

async function measureBandwidth() {
  const numVecs = (256 * MB) / 16
  const x = tf.randomUniform([4 * numVecs], 0, 2 ** 30, "int32")
  const backend = tf.backend() as WebGPUBackend
  const read = () => {
    const out = backend.runWebGPUProgram(new ReadProgram(), [x], "float32", [
      { type: "int32", data: [numVecs] },
    ])
    return tf.engine().makeTensorFromTensorInfo(out)
  }
  const numCalls = 10
  const ms = await timeRuns(() => {
    for (let i = 0; i < numCalls - 1; i++) read().dispose()
    return read()
  }, numCalls)
  x.dispose()
  return (16 * numVecs) / MB / ms // GB/s
}

// ---------------------------------------------------------------------------------------------------------------

export async function measureMatVec(log: Log) {
  const ceiling = await measureBandwidth()
  log(`  memory bandwidth (read 256 MB): ${ceiling.toFixed(1)} GB/s`)
  const fallbacksBefore = Object.values(packedStats.fallback).reduce((a, b) => a + b, 0)

  const weights = GROUPS.map(({ k, n, count, isLogits }) =>
    Array.from({ length: count }, () => makeWeight(k, n, isLogits)),
  )
  const xs = new Map([2048, 7680].map((k) => [k, tf.randomNormal([1, k])]))
  const product = (gi: number, w: tf.Tensor) => {
    const { k, isLogits } = GROUPS[gi]
    return isLogits ? tf.matMul(xs.get(k)!, w, false, true) : tf.matMul(xs.get(k)!, w)
  }

  let totalMs = 0
  let totalBytes = 0
  for (const [gi, group] of GROUPS.entries()) {
    const bytes = getPackedBytes(group.k * group.n)
    const groupBytes = bytes * group.count
    const reps = Math.max(
      1,
      Math.min(Math.ceil(MIN_BYTES / groupBytes), Math.floor(MAX_KERNELS / group.count)),
    )
    const ms = await timeRuns(() => {
      let last: tf.Tensor | undefined
      for (let r = 0; r < reps; r++) for (const w of weights[gi]) last = product(gi, w)
      return last!
    }, reps * group.count)
    const perToken = ms * group.count
    totalMs += perToken
    totalBytes += groupBytes
    const gbs = bytes / MB / ms
    log(
      `  ${group.name.padEnd(36)} ${(bytes / MB).toFixed(2).padStart(6)} MB: ${(1000 * ms).toFixed(0).padStart(5)} µs, ` +
        `${gbs.toFixed(1).padStart(5)} GB/s (${Math.round((100 * gbs) / ceiling)}%), ` +
        `× ${group.count} = ${perToken.toFixed(2)} ms/token`,
    )
  }
  log(
    `  sum per token: ${totalMs.toFixed(1)} ms for ${(totalBytes / MB).toFixed(0)} MB, ` +
      `${(totalBytes / MB / totalMs).toFixed(1)} GB/s (${Math.round((100 * totalBytes) / MB / totalMs / ceiling)}%)`,
  )

  // all products of a token in the order of the model, as in decoding (but without the other layers)
  const order: [number, tf.Tensor][] = []
  const counters = GROUPS.map(() => 0)
  const next = (gi: number) => order.push([gi, weights[gi][counters[gi]++]])
  for (const block of BLOCKS) {
    if (block === "A") {
      next(0) // q
      next(3) // k
      next(3) // v
      next(4) // gate
      next(0) // out
    } else for (let i = 0; i < 4; i++) next(0)
    next(1) // ffn gate
    next(1) // up
    next(2) // down
  }
  next(5)
  const tokenMs = await timeRuns(() => {
    let last: tf.Tensor | undefined
    for (let r = 0; r < 5; r++) for (const [gi, w] of order) last = product(gi, w)
    return last!
  }, 5)
  log(
    `  one token in model order (${order.length} products): ${tokenMs.toFixed(1)} ms, ` +
      `${(totalBytes / MB / tokenMs).toFixed(1)} GB/s`,
  )

  const fallbacks = Object.values(packedStats.fallback).reduce((a, b) => a + b, 0) - fallbacksBefore
  if (fallbacks)
    log(`  WARNING: ${fallbacks} fallbacks (unpacked weights), the times are not meaningful`)
  tf.dispose([...weights.flat(), ...xs.values()])
}

// ---------------------------------------------------------------------------------------------------------------
// variants of the matrix-vector program: the same results as the current one (random weights), then the time per
// token with the products of each size. pnpm test:webgpu matvec-sweep

function getSweepConfigs() {
  const configs: MatVecConfig[] = []
  for (const threadsPerRow of [2, 4, 8, 16, 32])
    for (const rowsPerThread of [1, 2, 4])
      for (const threads of [64, 128, 256]) configs.push({ threadsPerRow, rowsPerThread, threads })
  return configs
}

const isCurrent = (c: MatVecConfig) =>
  (Object.keys(c) as (keyof MatVecConfig)[]).every((key) => c[key] === MATVEC_CONFIG[key])

const formatConfig = ({ threadsPerRow, rowsPerThread, threads }: MatVecConfig) =>
  `${threadsPerRow} threads/row, ${rowsPerThread} rows/thread, ${threads} threads`

const storageOf = (w: tf.Tensor, k: number, n: number) => ({
  dataId: w.dataId,
  rows: n,
  cols: k,
  numWords: getPackedBytes(n * k) / 4,
})

function runConfig(x: tf.Tensor, w: tf.Tensor, k: number, n: number, config: MatVecConfig) {
  const backend = tf.backend() as WebGPUBackend
  const out = runMatMul(backend, x, storageOf(w, k, n), 1, [1, n], config)
  return tf.engine().makeTensorFromTensorInfo(out)
}

// rel. diff to the current program, worst of a few sizes (also fewer rows than a workgroup has)
async function checkConfig(config: MatVecConfig) {
  let worst = 0
  for (const [k, n] of [
    [2048, 2048],
    [7680, 2048],
    [2048, 16],
    [2048, 7680 + 128], // not a multiple of the rows of a workgroup
  ]) {
    const w = makePackedTensor(randomWeight(n, k, true), [k, n])
    const x = tf.randomNormal([1, k])
    const [ref, out] = [runConfig(x, w, k, n, MATVEC_CONFIG), runConfig(x, w, k, n, config)]
    worst = Math.max(worst, await maxRelDiff(out, ref))
    tf.dispose([w, x, ref, out])
  }
  return worst
}

export async function sweepMatVec(log: Log) {
  const configs = getSweepConfigs()
  const valid: MatVecConfig[] = []
  for (const config of configs) {
    const diff = await checkConfig(config)
    if (diff < 1e-5) valid.push(config)
    else log(`  FAIL ${formatConfig(config)}: rel. diff ${diff.toExponential(1)}`)
  }
  log(`  ${valid.length} of ${configs.length} variants give the same results`)

  const weights = GROUPS.map(({ k, n, count, isLogits }) =>
    Array.from({ length: count }, () => makeWeight(k, n, isLogits)),
  )
  const xs = new Map([2048, 7680].map((k) => [k, tf.randomNormal([1, k])]))
  // ms per product: [config][group]
  const times: number[][] = []
  for (const config of valid) {
    const row: number[] = []
    for (const [gi, { k, n, count }] of GROUPS.entries()) {
      const groupBytes = getPackedBytes(k * n) * count
      const reps = Math.max(
        1,
        Math.min(Math.ceil(MIN_BYTES / 2 / groupBytes), Math.floor(MAX_KERNELS / count)),
      )
      const ms = await timeRuns(() => {
        let last: tf.Tensor | undefined
        for (let r = 0; r < reps; r++)
          for (const w of weights[gi]) {
            last?.dispose()
            last = runConfig(xs.get(k)!, w, k, n, config)
          }
        return last!
      }, reps * count)
      row.push(ms)
    }
    times.push(row)
  }
  tf.dispose([...weights.flat(), ...xs.values()])

  const tokenMs = (row: number[]) => row.reduce((t, ms, gi) => t + ms * GROUPS[gi].count, 0)
  const ranked = valid
    .map((config, i) => ({ config, row: times[i] }))
    .toSorted((a, b) => tokenMs(a.row) - tokenMs(b.row))
  const describe = ({ config, row }: (typeof ranked)[number]) =>
    `${tokenMs(row).toFixed(2).padStart(6)} ms/token | ` +
    row
      .map(
        (ms, gi) =>
          `${(getPackedBytes(GROUPS[gi].k * GROUPS[gi].n) / MB / ms).toFixed(0).padStart(3)}`,
      )
      .join(" ") +
    ` GB/s | ${formatConfig(config)}${isCurrent(config) ? " (current)" : ""}`
  log(`  GB/s per size: ${GROUPS.map((g) => `${g.k}→${g.n}`).join(", ")}`)
  for (const entry of ranked.slice(0, 10)) log(`  ${describe(entry)}`)
  const current = ranked.find((e) => isCurrent(e.config))
  if (current && !ranked.slice(0, 10).includes(current)) log(`  ...\n  ${describe(current)}`)
  // the best for each size: whether one config fits all
  for (const [gi, group] of GROUPS.entries()) {
    const best = ranked.toSorted((a, b) => a.row[gi] - b.row[gi])[0]
    const gbs = getPackedBytes(group.k * group.n) / MB / best.row[gi]
    log(`  best for ${group.name}: ${gbs.toFixed(1)} GB/s, ${formatConfig(best.config)}`)
  }
}
