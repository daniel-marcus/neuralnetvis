const { basename, dirname, join, relative } = require("node:path")

// Turbopack loader for Monty (see next.config.ts): keeps its original WASM files out of the build

const FALLBACK = "fetchCompile(new URL(`./${name}`, import.meta.url))"

module.exports = function (source) {
  const { resourcePath } = this
  if (basename(resourcePath).startsWith("loadModule.")) {
    // our own one instead. Also for Node: that one is part of the server bundle, but never called
    const path = relative(
      dirname(resourcePath),
      join(__dirname, "../src/agent/tools/run-python/python-modules.ts"),
    )
    return `export { loadModule } from ${JSON.stringify(path)}`
  }
  // never called either, as the modules are passed to the worker
  if (!source.includes(FALLBACK)) throw new Error(`Monty has changed, check ${resourcePath}`)
  return source.replace(FALLBACK, "{ throw new Error(`missing module: ${name}`) }")
}
