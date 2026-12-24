import { useEffect, useRef, useState } from "react"

interface DropZoneProps {
  onDrop: (files: File[]) => void
}

// The entire screen, only visible while files are dragged over it
export function DropZone({ onDrop }: DropZoneProps) {
  const [isDragging, setIsDragging] = useState(false)
  const latest = useRef(onDrop)
  useEffect(() => {
    latest.current = onDrop
  })
  useEffect(() => {
    const onDrag = (e: DragEvent) => {
      if (!hasFiles(e)) return // e.g. selected text
      e.preventDefault() // allows to drop
      setIsDragging(true)
    }
    const onWindowDrop = (e: DragEvent) => {
      setIsDragging(false)
      if (!hasFiles(e)) return
      e.preventDefault() // the browser would open the file
      latest.current([...(e.dataTransfer?.files ?? [])])
    }
    window.addEventListener("dragenter", onDrag)
    window.addEventListener("dragover", onDrag)
    window.addEventListener("drop", onWindowDrop)
    return () => {
      window.removeEventListener("dragenter", onDrag)
      window.removeEventListener("dragover", onDrag)
      window.removeEventListener("drop", onWindowDrop)
    }
  }, [])
  if (!isDragging) return null
  return (
    <div
      className="fixed inset-0 z-50 p-main bg-background/80"
      // covers everything and its children get no events: only fired when leaving the window
      onDragLeave={() => setIsDragging(false)}
    >
      <div className="h-full flex items-center justify-center border border-dashed border-marker text-marker pointer-events-none">
        drop text files to attach them
      </div>
    </div>
  )
}

const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes("Files")
