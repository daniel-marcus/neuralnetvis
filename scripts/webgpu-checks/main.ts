import * as tf from "@tensorflow/tfjs"
import type { WebGPUBackend } from "@tensorflow/tfjs-backend-webgpu"
import "@tensorflow/tfjs-backend-webgpu"
import { skipIdentityTransposes } from "@/model/skip-identity-transposes"
import { registerPackedKernels } from "@/model/packed/packed"
import { enableShaderF16 } from "@/model/packed/shader-f16"
import { runChecks, measureSpeed } from "./checks"
import { runSceneChecks } from "./scene-checks"
import { runSamplerChecks } from "./sampler-checks"
import { isConfigArg, measureChat } from "./chat-speed"
import { measureMatVec, sweepMatVec } from "./matvec-speed"
import { measurePrefill, profilePrefill } from "./prefill-speed"

// page for checks.ts: buttons, or window.webgpuChecks.run() (run.mts)

const logEl = document.getElementById("log")!
const log = (line: string) => {
  logEl.textContent += `${line}\n`
  console.log(line)
}

async function init() {
  enableShaderF16()
  await tf.setBackend("webgpu")
  // as tf-backend.ts (not imported: it depends on the app's store)
  tf.env().set("WEBGPU_CPU_FORWARD", false)
  tf.env().set("WEBGPU_DEFERRED_SUBMIT_BATCH_SIZE", 60)
  skipIdentityTransposes("webgpu")
  registerPackedKernels()
  log(`backend: ${tf.getBackend()}`)
  const { device } = tf.backend() as WebGPUBackend
  device?.addEventListener("uncapturederror", ({ error }) => {
    gpuErrors.push(error.message)
    if (gpuErrors.length <= 3) log(`GPU ERROR ${error.message}`)
  })
}

const gpuErrors: string[] = []

const ready = init()

// parts to run, e.g. only "speed"
async function run(parts = ["checks", "scene", "sampler", "speed"]) {
  await ready
  if (tf.getBackend() !== "webgpu") throw new Error("WebGPU not available")
  if (parts.includes("speed")) {
    log("[speed: matrix products of LFM2.5-350M]")
    await measureSpeed(log)
  }
  if (parts.includes("speed") || parts.includes("matvec")) {
    log("[speed: 4-bit matrix-vector products of LFM3-1.7B, 1 token]")
    await measureMatVec(log)
  }
  if (parts.includes("matvec-sweep")) {
    log("[speed: variants of the 4-bit matrix-vector program, LFM3-1.7B]")
    await sweepMatVec(log)
  }
  if (parts.includes("chat")) {
    log("[speed: answers of LFM3-1.7B in the chat]")
    await measureChat(log, parts.filter(isConfigArg), parts.includes("tap"))
  }
  if (parts.includes("prefill")) {
    log("[speed: LFM3-1.7B reads a prompt]")
    await measurePrefill(log, parts)
  }
  if (parts.includes("prefill-profile")) {
    log("[GPU time per program: LFM3-1.7B reads a prompt]")
    await profilePrefill(log, parts)
  }
  const results = []
  if (parts.includes("checks")) results.push(await runChecks(log))
  if (parts.includes("scene")) results.push(await runSceneChecks(log))
  if (parts.includes("sampler")) results.push(await runSamplerChecks(log))
  // e.g. an invalid program: it doesn't run, but tfjs doesn't throw
  if (gpuErrors.length) results.push({ passed: 0, failed: [`GPU errors (${gpuErrors.length})`] })
  const passed = results.reduce((sum, r) => sum + r.passed, 0)
  const failed = results.flatMap((r) => r.failed)
  log(
    `== ${passed} passed, ${failed.length} failed${failed.length ? `: ${failed.join(", ")}` : ""}`,
  )
  return { passed, failed }
}

document.getElementById("run")!.addEventListener("click", () => run(["checks", "scene", "sampler"]))
document.getElementById("speed")!.addEventListener("click", () => run(["speed"]))
Object.assign(window, { webgpuChecks: { run } })
