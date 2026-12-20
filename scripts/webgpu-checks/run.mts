import path from "path"
import { fileURLToPath } from "url"
import puppeteer from "puppeteer"
import { createServer } from "vite"

// WebGPU checks of packed 4-bit weights (src/model/packed) in Chrome, see checks.ts: pnpm test:webgpu
// The Node tests (vitest) have no WebGPU. Run after changes to src/model/packed and after tfjs updates
// (packed.ts patches the WebGPU backend). Exit code 1 if a check fails.

const root = path.dirname(fileURLToPath(import.meta.url))

interface ChecksWindow {
  webgpuChecks: { run: (parts?: string[]) => Promise<{ failed: string[] }> }
}

async function main() {
  const server = await createServer({ root, configFile: path.join(root, "vite.config.mts") })
  await server.listen()
  const url = server.resolvedUrls?.local[0] ?? "http://localhost:5199/"
  const browser = await puppeteer.launch({
    channel: "chrome", // the installed Chrome: WebGPU with the real GPU
    headless: true,
    args: ["--enable-gpu", "--enable-unsafe-webgpu"],
  })
  try {
    const page = await browser.newPage()
    page.on("console", (msg) => console.log(msg.text()))
    page.on("pageerror", (e) => console.error(e))
    await page.goto(url)
    const parts = process.argv.slice(2) // "checks" and/or "speed", default: both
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
