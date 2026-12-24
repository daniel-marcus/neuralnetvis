import path from "path"
import { fileURLToPath } from "url"
import { createServer } from "vite"
import type * as cli from "./cli"

// Evals of the agent (src/agent) with a local Ollama model, pnpm eval --help. Not part of the tests: they need a
// model, take minutes and the results vary. Vite resolves the imports of the app ("@/...", without extensions)

const dir = path.dirname(fileURLToPath(import.meta.url))

async function main() {
  const server = await createServer({
    root: path.join(dir, "../.."),
    configFile: false,
    appType: "custom",
    logLevel: "error",
    cacheDir: "node_modules/.vite-agent-evals",
    server: { middlewareMode: true, watch: null, ws: false },
    optimizeDeps: { noDiscovery: true },
    resolve: { tsconfigPaths: true },
  })
  try {
    const { main: runCli } = (await server.ssrLoadModule(path.join(dir, "cli.ts"))) as typeof cli
    await runCli(process.argv.slice(2))
  } finally {
    await server.close()
  }
}

main().then(
  () => process.exit(0), // the workers of run_python would keep the process alive
  (e) => {
    console.error(e instanceof Error ? e.message : e)
    process.exit(1)
  },
)
