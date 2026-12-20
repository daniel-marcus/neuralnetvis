import { defineConfig } from "vite"

// page for the WebGPU checks of packed 4-bit weights, see run.mts
export default defineConfig({
  cacheDir: "../../node_modules/.vite-webgpu-checks",
  server: { port: 5199, strictPort: true },
  resolve: { tsconfigPaths: true }, // "@/..." of the app
})
