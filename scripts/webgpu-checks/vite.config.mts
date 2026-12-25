import { defineConfig } from "vite"
import { modelFiles } from "./model-files.mts"

// page for the WebGPU checks of packed 4-bit weights, see run.mts
export default defineConfig({
  cacheDir: "../../node_modules/.vite-webgpu-checks",
  publicDir: "../../public", // model.json of the models
  plugins: [modelFiles()],
  optimizeDeps: { include: ["@huggingface/tokenizers"] }, // imported later: would reload the page
  server: { port: 5199, strictPort: true },
  resolve: { tsconfigPaths: true }, // "@/..." of the app
})
