import { files } from "@/agent/files"
import { useGlobalStore } from "@/store"
import type { MouseEvent, ReactNode } from "react"

interface DownloadLinkProps {
  path: string // of a file of the model
  children: ReactNode
}

// Reads the file when clicked: the model may have changed or deleted it since. Only a download, never opened as a
// page: HTML of the model must not run on our origin
export function DownloadLink({ path, children }: DownloadLinkProps) {
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => {
    if (!isFile(path)) {
      e.preventDefault()
      return useGlobalStore.getState().chat.print(`no such file: ${path}`)
    }
    const content = files.read(path).toWellFormed() // encodeURIComponent throws for half emojis
    e.currentTarget.href = `data:text/plain;charset=utf-8,${encodeURIComponent(content)}`
  }
  return (
    <a
      href="#"
      download={path.split("/").at(-1)}
      className="text-white underline hover:text-marker"
      onClick={onClick}
    >
      {children}
    </a>
  )
}

export function isFile(path: string) {
  try {
    return files.has(path)
  } catch {
    return false // empty path
  }
}
