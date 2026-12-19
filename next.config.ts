// import TerserPlugin from "terser-webpack-plugin"
import { version } from "./package.json"
import type { NextConfig } from "next"

const nextConfig: NextConfig = {
  reactStrictMode: false,
  output: "export",
  env: {
    APP_VERSION: version,
  },
  // Type checking already runs separately via `pnpm check` (pre-commit hook + CI)
  typescript: { ignoreBuildErrors: true },
  // Don't let `next dev` write managed blocks into AGENTS.md
  agentRules: false,
  turbopack: {
    rules: {
      // the WASM file of the Python sandbox would be too large for Cloudflare Pages (max. 25 MiB)
      "**/@pydantic/monty/dist/worker/{loadModule.*,component/monty.component}.js": {
        loaders: ["./scripts/monty-turbopack-loader.cjs"],
      },
    },
  },
  experimental: {
    agentUpgrade: false,
  },
}

export default nextConfig
