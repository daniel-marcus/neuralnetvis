import { files } from "../files"

const BATCH_SIZE = 32 // files that are read at the same time

/** The content is undefined if a file can't be read (binary, too large, deleted) */
export async function* readBatches(paths: string[], signal?: AbortSignal) {
  for (let i = 0; i < paths.length; i += BATCH_SIZE) {
    signal?.throwIfAborted()
    const batch = paths.slice(i, i + BATCH_SIZE)
    yield await Promise.all(
      batch.map(async (path) => ({
        path,
        content: await files.read(path).catch(() => undefined),
      })),
    )
  }
}
