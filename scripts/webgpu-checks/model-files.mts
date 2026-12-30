import fs from "fs"
import path from "path"
import { Readable } from "stream"
import { pipeline } from "stream/promises"
import type { Plugin } from "vite"

// Files of Hugging Face models for benchmarks, kept in .models (gitignored): downloaded once, then served from there.
// /huggingface/<org>/<repo>/resolve/<commit>/<file>, see useLocalModelFiles in chat-speed.ts

const MODELS_DIR = path.join(import.meta.dirname, "../../.models")

// only fixed commits: the files never change
const FILE_PATH = /^\/([\w-][\w.-]*\/[\w-][\w.-]*)\/resolve\/([0-9a-f]{40})\/([\w-][\w.-]*)$/

export function modelFiles(): Plugin {
  const downloads = new Map<string, Promise<void>>()
  return {
    name: "model-files",
    configureServer(server) {
      // oxlint-disable-next-line oxc/no-async-endpoint-handlers -- handles its errors itself (try/catch)
      server.middlewares.use("/huggingface", async (req, res) => {
        const urlPath = (req.url ?? "").split("?")[0]
        const match = FILE_PATH.exec(urlPath)
        if (!match) {
          res.statusCode = 404
          return res.end()
        }
        const [, repo, commit, name] = match
        const file = path.join(MODELS_DIR, repo, commit, name)
        try {
          if (!fs.existsSync(file)) {
            let download = downloads.get(file)
            if (!download) {
              download = downloadFile(`https://huggingface.co${urlPath}`, file)
              downloads.set(file, download)
            }
            await download.finally(() => downloads.delete(file))
          }
          res.setHeader("Content-Length", fs.statSync(file).size)
          await pipeline(fs.createReadStream(file), res)
        } catch (e) {
          console.error(e)
          if (res.headersSent) return res.destroy()
          res.statusCode = 502
          res.end()
        }
      })
    },
  }
}

async function downloadFile(url: string, file: string) {
  console.log(`downloading ${url}`)
  const res = await fetch(url)
  if (!res.ok || !res.body) throw new Error(`can't download ${url} (status ${res.status})`)
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const partial = `${file}.part` // renamed when complete
  await pipeline(Readable.fromWeb(res.body), fs.createWriteStream(partial))
  const expected = Number(res.headers.get("content-length"))
  const isCompressed = !!res.headers.get("content-encoding")
  if (expected && !isCompressed && fs.statSync(partial).size !== expected)
    throw new Error(`incomplete download of ${url}`)
  fs.renameSync(partial, file)
}
