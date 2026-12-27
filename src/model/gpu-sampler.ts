import * as tf from "@tensorflow/tfjs"
import type { WebGPUBackend, WebGPUProgram } from "@tensorflow/tfjs-backend-webgpu"
import { webgpu_util } from "@tensorflow/tfjs-backend-webgpu"

// Picks the next token on the GPU (WebGPU), with the same probabilities as pickToken in agent/backends/tfjs.ts: the
// next forward pass can start without waiting for the logits (LFM3: 128000) in JS.
// Checked on real WebGPU in scripts/webgpu-checks (pnpm test:webgpu)

export interface SamplingOptions {
  temperature?: number // 0: the most likely token
  topP?: number
  repetitionPenalty?: number
}

// topP needs the sorted probabilities: only in JS
export const canSampleOnGpu = ({ temperature = 0, topP = 1 }: SamplingOptions) =>
  tf.getBackend() === "webgpu" && (temperature <= 0 || topP >= 1)

type Size3 = [number, number, number]
type Uniforms = { type: string; data: number[] }[]

const BLOCK_SIZE = 256 // tokens per workgroup
const THREADS = 64

// a: [value, token], the first one of equal values as in JS
const IS_BETTER_SNIPPET = `
  fn isBetter(a : vec2<f32>, b : vec2<f32>) -> bool {
    return a.x > b.x || (a.x == b.x && a.y < b.y);
  }
`

// The best [value, token] of each block. Samples with the Gumbel-max trick: the token with the largest
// logit - temperature · log(E) has the probabilities of softmax(logits / temperature), with E = -log(1 - u) from the
// exponential distribution, u uniform in (0, 1)
class BlockBestProgram implements WebGPUProgram {
  variableNames = ["L", "S"]
  outputShape: number[]
  shaderKey = "sampleBlockBest"
  dispatchLayout = { x: [0, 1] }
  dispatch: Size3
  workgroupSize: Size3 = [THREADS, 1, 1]
  uniforms = "vocabSize : i32, seed : i32, temperature : f32, penalty : f32,"

  constructor(numBlocks: number) {
    this.outputShape = [numBlocks, 2]
    this.dispatch = [numBlocks, 1, 1]
  }

  getUserCode() {
    return `
      ${IS_BETTER_SNIPPET}
      var<workgroup> best : array<vec2<f32>, ${THREADS}>;
      // PCG hash
      fn hash(v : u32) -> u32 {
        let state = v * 747796405u + 2891336453u;
        let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
      }
      fn getNoise(token : i32) -> f32 {
        let bits = hash(hash(u32(token)) ^ u32(uniforms.seed));
        // never 0 or 1: the noise has to be finite
        let u = min((f32(bits) + 0.5) / 4294967296.0, 0.999999);
        // the likely winners have a small u, where log(1 - u) is not accurate: Taylor series
        let e = select(-log(1.0 - u), u * (1.0 + u * (0.5 + u / 3.0)), u < 0.01);
        return -log(e);
      }
      fn main(index : i32) {
        let lane = i32(localIndex);
        let block = i32(workgroupId.x);
        let start = block * ${BLOCK_SIZE};
        let end = min(start + ${BLOCK_SIZE}, uniforms.vocabSize);
        var b = vec2<f32>(-3e38, f32(start + lane));
        for (var token = start + lane; token < end; token = token + ${THREADS}) {
          var value = L[token];
          if (S[token] > 0.0) {
            value = select(value / uniforms.penalty, value * uniforms.penalty, value < 0.0);
          }
          if (uniforms.temperature > 0.0) {
            value = value + uniforms.temperature * getNoise(token);
          }
          let candidate = vec2<f32>(value, f32(token));
          if (isBetter(candidate, b)) {
            b = candidate;
          }
        }
        best[lane] = b;
        workgroupBarrier();
        if (lane == 0) {
          for (var i = 1; i < ${THREADS}; i = i + 1) {
            if (isBetter(best[i], b)) {
              b = best[i];
            }
          }
          result[2 * block] = b.x;
          result[2 * block + 1] = b.y;
        }
      }
    `
  }
}

// the token [1, 1] of the best block
class BestProgram implements WebGPUProgram {
  variableNames = ["B"]
  outputShape = [1, 1]
  shaderKey = "sampleBest"
  dispatchLayout = { x: [0, 1] }
  dispatch: Size3 = [1, 1, 1]
  workgroupSize: Size3 = [1, 1, 1]
  uniforms = "numBlocks : i32,"

  getUserCode() {
    return `
      ${IS_BETTER_SNIPPET}
      fn main(index : i32) {
        var b = vec2<f32>(B[0], B[1]);
        for (var i = 1; i < uniforms.numBlocks; i = i + 1) {
          let candidate = vec2<f32>(B[2 * i], B[2 * i + 1]);
          if (isBetter(candidate, b)) {
            b = candidate;
          }
        }
        result[0] = i32(b.y);
      }
    `
  }
}

// the seen tokens (1, others 0) with the new one
class AddSeenProgram implements WebGPUProgram {
  variableNames = ["S", "T"]
  outputShape: number[]
  shaderKey = "sampleAddSeen"
  dispatchLayout = { x: [0] }
  dispatch: Size3
  workgroupSize: Size3 = [64, 1, 1]
  size = true

  constructor(vocabSize: number) {
    this.outputShape = [vocabSize]
    this.dispatch = webgpu_util.computeDispatch(
      this.dispatchLayout,
      this.outputShape,
      this.workgroupSize,
    )
  }

  getUserCode() {
    return `
      fn main(index : i32) {
        if (index < uniforms.size) {
          result[index] = select(S[index], 1.0, index == T[0]);
        }
      }
    `
  }
}

function run(
  program: WebGPUProgram,
  inputs: tf.Tensor[],
  dtype: "float32" | "int32",
  uniforms?: Uniforms,
) {
  const out = (tf.backend() as WebGPUBackend).runWebGPUProgram(program, inputs, dtype, uniforms)
  return tf.engine().makeTensorFromTensorInfo(out)
}

export class GpuSampler {
  private seen: tf.Tensor // [vocabSize]
  private temperature: number
  private penalty: number

  // seen: all tokens of the text so far
  constructor(
    private vocabSize: number,
    seen: Iterable<number>,
    { temperature = 0, repetitionPenalty = 1 }: SamplingOptions,
  ) {
    const mask = new Float32Array(vocabSize)
    for (const token of seen) mask[token] = 1
    this.seen = tf.tensor1d(mask)
    this.temperature = temperature
    this.penalty = repetitionPenalty
  }

  // logits of one position (vocabSize values) → the token [1, 1] on the GPU
  next(logits: tf.Tensor): tf.Tensor {
    const numBlocks = Math.ceil(this.vocabSize / BLOCK_SIZE)
    const best = run(new BlockBestProgram(numBlocks), [logits, this.seen], "float32", [
      { type: "int32", data: [this.vocabSize] },
      { type: "int32", data: [Math.floor(Math.random() * 2 ** 31)] },
      { type: "float32", data: [this.temperature] },
      { type: "float32", data: [this.penalty] },
    ])
    const token = run(new BestProgram(), [best], "int32", [{ type: "int32", data: [numBlocks] }])
    best.dispose()
    if (this.penalty !== 1) {
      const seen = run(new AddSeenProgram(this.vocabSize), [this.seen, token], "float32")
      this.seen.dispose()
      this.seen = seen
    }
    return token
  }

  dispose() {
    this.seen.dispose()
  }
}
