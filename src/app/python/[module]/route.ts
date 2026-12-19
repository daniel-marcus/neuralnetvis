import { readFile } from "node:fs/promises"
import { join } from "node:path"
import { promisify } from "node:util"
import { gzip } from "node:zlib"
import { PYTHON_MODULES } from "@/agent/tools/run-python/python-modules"

// The WASM modules of the Python sandbox as static files, gzipped: Cloudflare Pages only takes files up to 25 MiB

const MODULE_DIR = join(process.cwd(), "node_modules/@pydantic/monty/dist/worker/component")

export const dynamic = "force-static"
export const dynamicParams = false

export const generateStaticParams = () => PYTHON_MODULES.map((name) => ({ module: `${name}.gz` }))

export async function GET(_request: Request, { params }: { params: Promise<{ module: string }> }) {
  const { module } = await params
  const wasm = await readFile(join(MODULE_DIR, module.replace(/\.gz$/, "")))
  const body = await promisify(gzip)(wasm, { level: 9 })
  return new Response(new Uint8Array(body), { headers: { "Content-Type": "application/gzip" } })
}
