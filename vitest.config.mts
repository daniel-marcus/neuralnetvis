import { defineConfig } from "vitest/config"

export default defineConfig({
  test: {
    environment: "node",
    setupFiles: ["./vitest.setup.ts"],
    // reuse the workers across test files: importing tfjs-node per file takes longer than most tests
    isolate: false,
    maxWorkers: 4, // fewer workers load tfjs less often (3-4 fastest, 8 cores)
  },
  resolve: {
    tsconfigPaths: true,
  },
})
