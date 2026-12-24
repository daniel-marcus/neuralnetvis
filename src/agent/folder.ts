import ignore, { type Ignore } from "ignore"
import { checkFileSize, type MountedFolder } from "./files"
import { decodeText } from "./text"

// A local folder of the user, e.g. a repo, see FileStore.mount. Only reads: nothing here can change the folder

const MAX_FILES = 10_000

// also if the folder's own .gitignore includes them again
const ALWAYS_IGNORED = [".git", "node_modules", ".venv", "__pycache__", ".DS_Store"]

// Never shown to the model: it may run on a server, and its tools can send requests
const SECRETS = [
  ".env*",
  "!.env.example",
  "!.env.sample",
  "!.env.template",
  ".envrc",
  ".npmrc",
  ".netrc",
  ".pypirc",
  ".git-credentials",
  ".ssh",
  ".aws",
  "id_rsa*",
  "id_ed25519*",
  "id_ecdsa*",
  "credentials.json",
  "*.pem",
  "*.key",
  "*.p12",
  "*.pfx",
  "*.keystore",
]

// Without reading them. Others are recognized when they are read
const BINARY =
  /\.(png|jpe?g|gif|webp|avif|ico|icns|bmp|tiff?|psd|pdf|zip|gz|tgz|bz2|xz|zst|7z|rar|jar|class|wasm|bin|exe|dll|so|dylib|o|a|pyc|woff2?|ttf|otf|eot|mp[34]|m4a|wav|ogg|flac|mov|avi|webm|mkv|sqlite3?|db|npy|npz|h5|hdf5|onnx|safetensors|gguf|pt|pth|pkl|parquet|glb)$/i

interface Rules {
  prefix: string // directory of the .gitignore, "" or with a slash at the end
  matcher: Ignore
}

interface Directory {
  handle: FileSystemDirectoryHandle
  prefix: string
  rules: Rules[] // of the parents, outermost first
}

/** Finds the text files, their content is only read when needed. Files that are added later are missing. */
export async function scanFolder(folder: FileSystemDirectoryHandle): Promise<MountedFolder> {
  const files: MountedFolder["files"] = new Map()
  const alwaysIgnored = ignore().add([...ALWAYS_IGNORED, ...SECRETS])
  // by level: with too many files, the deepest ones are missing
  let level: Directory[] = [{ handle: folder, prefix: "", rules: [] }]
  while (level.length) {
    const next: Directory[] = []
    for (const { entries, prefix, rules } of await Promise.all(level.map(readDirectory))) {
      for (const [name, handle] of entries) {
        const path = prefix + name
        const isDirectory = handle.kind === "directory"
        const rulePath = isDirectory ? `${path}/` : path
        if (alwaysIgnored.ignores(rulePath) || isIgnored(rulePath, rules)) continue
        if (isDirectory) {
          next.push({ handle: handle as FileSystemDirectoryHandle, prefix: `${path}/`, rules })
        } else if (!BINARY.test(name)) {
          if (files.size >= MAX_FILES) return { name: folder.name, files, isIncomplete: true }
          const key = path.normalize("NFC") // macOS has decomposed umlauts, typed ones are composed
          files.set(key, () => readFile(handle as FileSystemFileHandle, key))
        }
      }
    }
    level = next
  }
  return { name: folder.name, files, isIncomplete: false }
}

async function readDirectory({ handle, prefix, rules }: Directory) {
  const entries: [string, FileSystemHandle][] = []
  for await (const entry of handle.entries()) entries.push(entry)
  const gitignore = entries.find(([name, { kind }]) => name === ".gitignore" && kind === "file")
  if (!gitignore) return { entries, prefix, rules }
  const file = await (gitignore[1] as FileSystemFileHandle).getFile()
  const matcher = ignore().add(await file.text())
  return { entries, prefix, rules: [...rules, { prefix, matcher }] }
}

// the innermost .gitignore with a matching rule decides
function isIgnored(path: string, rules: Rules[]) {
  for (const { prefix, matcher } of rules.toReversed()) {
    const { ignored, unignored } = matcher.test(path.slice(prefix.length))
    if (ignored || unignored) return ignored
  }
  return false
}

async function readFile(handle: FileSystemFileHandle, path: string) {
  const file = await handle.getFile() // the current version
  checkFileSize(path, file.size / 3) // see addUserFile
  const content = decodeText(await file.arrayBuffer())
  if (content === undefined) throw new Error(`not a text file (UTF-8): ${path}`)
  checkFileSize(path, content.length)
  return content
}
