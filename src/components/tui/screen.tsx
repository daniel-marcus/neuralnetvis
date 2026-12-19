import { useCallback, useEffect, useLayoutEffect, useRef } from "react"
import type { CSSProperties, ReactNode, RefObject } from "react"

const PINNED_THRESHOLD = 8 // px from the bottom

// Keeps the end of the content in view, unless the user has scrolled up. Checked after each render of the
// component: new content has to render it
export function useAutoScroll() {
  const scrollRef = useRef<HTMLDivElement>(null)
  const isPinned = useRef(true)
  const scrollToBottom = useCallback(() => {
    isPinned.current = true
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [])
  const onScroll = useCallback(() => {
    const el = scrollRef.current
    if (!el) return
    isPinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < PINNED_THRESHOLD
  }, [])
  useLayoutEffect(() => {
    if (isPinned.current) scrollToBottom()
  })
  return { scrollRef, scrollToBottom, onScroll }
}

interface ScreenProps {
  scrollRef: RefObject<HTMLDivElement | null>
  inputRef: RefObject<HTMLDivElement | null> // focussed by a click anywhere
  onScroll: () => void
  className?: string
  style?: CSSProperties
  children: ReactNode
}

// full screen text output on top of the app
export function Screen({
  scrollRef,
  inputRef,
  onScroll,
  className = "",
  style,
  children,
}: ScreenProps) {
  useBodyScrollLock()
  const focusInput = () => {
    if (window.getSelection()?.toString()) return // allow copying output
    inputRef.current?.focus({ preventScroll: true })
  }
  return (
    <div
      ref={scrollRef}
      // no scroll anchoring: it would keep the focussed prompt in place when output above it is expanded
      className={`fixed inset-0 z-40 overflow-y-auto [overflow-anchor:none] bg-background text-foreground p-main whitespace-pre-wrap wrap-break-word cursor-text ${className}`}
      style={style}
      onClick={focusInput}
      onScroll={onScroll}
    >
      {children}
    </div>
  )
}

function useBodyScrollLock() {
  useEffect(() => {
    document.body.classList.add("overflow-hidden")
    return () => document.body.classList.remove("overflow-hidden")
  }, [])
}
