import path from "path"
import { fileURLToPath } from "url"
import puppeteer from "puppeteer"
import { createServer } from "vite"

// WebGPU checks in Chrome, pnpm test:webgpu: packed 4-bit weights (src/model/packed, checks.ts), activations in the
// buffers of the scene (scene-checks.ts), sampling on the GPU (sampler-checks.ts)
// The Node tests (vitest) have no WebGPU. Run after changes to src/model/packed or gpu-sampler.ts and after tfjs updates
// (packed.ts patches the WebGPU backend). Exit code 1 if a check fails.

const root = path.dirname(fileURLToPath(import.meta.url))

interface ChecksWindow {
  webgpuChecks: { run: (parts?: string[]) => Promise<{ failed: string[] }> }
}

async function main() {
  const server = await createServer({
    root,
    configFile: path.join(root, "vite.config.mts"),
    server: { hmr: false, watch: null }, // edits during a run would reload the page
  })
  await server.listen()
  const url = server.resolvedUrls?.local[0] ?? "http://localhost:5199/"
  const browser = await puppeteer.launch({
    channel: "chrome", // the installed Chrome: WebGPU with the real GPU
    headless: true,
    protocolTimeout: 0, // no limit: the first download of a model can take minutes
    args: ["--enable-gpu", "--enable-unsafe-webgpu"],
  })
  try {
    const page = await browser.newPage()
    page.on("console", (msg) => console.log(msg.text()))
    page.on("pageerror", (e) => console.error(e))
    await page.goto(url)
    const parts = process.argv.slice(2) // "checks", "scene", "sampler", "speed" (incl. matvec), "matvec" and/or
    // "matvec-sweep", "chat", "prefill", "prefill-profile" (these download LFM3-1.7B once, see chat-speed.ts and
    // prefill-speed.ts), default: the first four
    const { failed } = await page.evaluate(
      (p) => (window as unknown as ChecksWindow).webgpuChecks.run(p.length ? p : undefined),
      parts,
    )
    process.exitCode = failed.length ? 1 : 0
  } finally {
    await browser.close()
    await server.close()
  }
}

main().catch((e) => {
  console.error(e)
  process.exit(1)
})
