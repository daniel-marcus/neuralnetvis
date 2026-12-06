// import TerserPlugin from "terser-webpack-plugin"
import { version } from "./package.json"
import type { NextConfig } from "next"

const nextConfig: NextConfig = {
  reactStrictMode: false,
  output: "export",
  env: {
    APP_VERSION: version,
  },
  // Type checking already runs separately via `pnpm typecheck` (pre-commit hook + CI)
  typescript: { ignoreBuildErrors: true },
  // Don't let `next dev` write managed blocks into AGENTS.md
  agentRules: false,
  experimental: {
    agentUpgrade: false,
  },
}

export default nextConfig
