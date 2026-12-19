// Replaces Monty's loader in the browser (see next.config.ts): loads the WASM modules gzipped, see
// src/app/python/[module]/route.ts

export const PYTHON_MODULES = [
  "monty.component.core.wasm", // the interpreter, 27 MiB (9 MB gzipped)
  "monty.component.core2.wasm",
  "monty.component.core3.wasm",
  "monty.component.core4.wasm",
]

export const loadModule = async () =>
  Object.fromEntries(await Promise.all(PYTHON_MODULES.map(load)))

async function load(name: string) {
  const response = await fetch(`/python/${name}.gz`)
  if (!response.ok || !response.body) throw new Error(`failed to load Python: ${response.status}`)
  const wasm = response.body.pipeThrough(new DecompressionStream("gzip"))
  const headers = { "Content-Type": "application/wasm" }
  return [name, await WebAssembly.compileStreaming(new Response(wasm, { headers }))] as const
}
