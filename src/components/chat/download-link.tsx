import { files } from "@/agent/files"
import { useGlobalStore } from "@/store"
import { downloadBlob } from "@/utils/download"
import type { MouseEvent, ReactNode } from "react"

const LINK_CLASS = "text-white underline decoration-muted hover:text-marker hover:decoration-marker"

interface DownloadLinkProps {
  path: string // of a file of the model
  children: ReactNode
}

// Reads the file when clicked: the model may have changed or deleted it since. Only a download, never opened as a
// page: HTML of the model must not run on our origin
export function DownloadLink({ path, children }: DownloadLinkProps) {
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => {
    e.preventDefault()
    void download(path)
  }
  return (
    <a href="#" download={path.split("/").at(-1)} className={LINK_CLASS} onClick={onClick}>
      {children}
    </a>
  )
}

async function download(path: string) {
  try {
    const content = await files.read(path)
    downloadBlob(new Blob([content], { type: "text/plain;charset=utf-8" }), path.split("/").at(-1)!)
  } catch (e) {
    useGlobalStore.getState().chat.notify(e instanceof Error ? e.message : String(e))
  }
}

// All files in memory as a zip, also with their content when clicked
export const DownloadAllLink = ({ children }: { children: ReactNode }) => (
  <button className={LINK_CLASS} onClick={downloadAll}>
    {children}
  </button>
)

async function downloadAll() {
  const { notify } = useGlobalStore.getState().chat
  if (!files.list().length) return notify("no files anymore")
  try {
    downloadBlob(await zipFiles(), "files.zip")
  } catch (e) {
    notify(`download failed: ${e instanceof Error ? e.message : String(e)}`)
  }
}

export async function zipFiles() {
  const contents = files.entries()
  const { default: JSZip } = await import("jszip") // only loaded when needed
  const zip = new JSZip()
  for (const [path, content] of contents) zip.file(path, content.toWellFormed())
  return zip.generateAsync({ type: "blob", compression: "DEFLATE" })
}

export function isFile(path: string) {
  try {
    return files.has(path)
  } catch {
    return false // empty path
  }
}
