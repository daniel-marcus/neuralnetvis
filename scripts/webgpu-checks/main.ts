import * as tf from "@tensorflow/tfjs"
import "@tensorflow/tfjs-backend-webgpu"
import { skipIdentityTransposes } from "@/model/skip-identity-transposes"
import { registerPackedKernels } from "@/model/packed/packed"
import { runChecks, measureSpeed } from "./checks"

// page for checks.ts: buttons, or window.webgpuChecks.run() (run.mts)

const logEl = document.getElementById("log")!
const log = (line: string) => {
  logEl.textContent += `${line}\n`
  console.log(line)
}

async function init() {
  await tf.setBackend("webgpu")
  // as tf-backend.ts (not imported: it depends on the app's store)
  skipIdentityTransposes("webgpu")
  registerPackedKernels()
  log(`backend: ${tf.getBackend()}`)
}

const ready = init()

// parts to run, e.g. only "speed"
async function run(parts = ["checks", "speed"]) {
  await ready
  if (tf.getBackend() !== "webgpu") throw new Error("WebGPU not available")
  if (parts.includes("speed")) {
    log("[speed: matrix products of LFM2.5-350M]")
    await measureSpeed(log)
  }
  if (!parts.includes("checks")) return { passed: 0, failed: [] }
  const result = await runChecks(log)
  const { passed, failed } = result
  log(
    `== ${passed} passed, ${failed.length} failed${failed.length ? `: ${failed.join(", ")}` : ""}`,
  )
  return result
}

document.getElementById("run")!.addEventListener("click", () => run(["checks"]))
document.getElementById("speed")!.addEventListener("click", () => run(["speed"]))
Object.assign(window, { webgpuChecks: { run } })
