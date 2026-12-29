import { useCallback, useEffect, useLayoutEffect, useRef } from "react"
import type { CSSProperties, ReactNode, RefObject } from "react"

const PINNED_THRESHOLD = 8 // px from the bottom

// Keeps the end of the content in view, unless the user has scrolled up. Checked after each render of the
// component: new content has to render it
export function useAutoScroll() {
  const scrollRef = useRef<HTMLDivElement>(null)
  const isPinned = useRef(true)
  const lastTop = useRef(0)
  const scrollToBottom = useCallback(() => {
    isPinned.current = true
    const el = scrollRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
    lastTop.current = el.scrollTop
  }, [])
  const onScroll = useCallback(() => {
    const el = scrollRef.current
    if (!el) return
    // only unpinned by scrolling up: the content or the container may have been resized since the last frame
    const isAtEnd = el.scrollHeight - el.scrollTop - el.clientHeight < PINNED_THRESHOLD
    if (isAtEnd) isPinned.current = true
    else if (el.scrollTop < lastTop.current) isPinned.current = false
    lastTop.current = el.scrollTop
  }, [])
  useLayoutEffect(() => {
    if (isPinned.current) scrollToBottom()
  })
  // e.g. when the footer grows. Expanded content doesn't resize the scroll container itself
  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const observer = new ResizeObserver(() => {
      if (isPinned.current) scrollToBottom()
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [scrollToBottom])
  return { scrollRef, scrollToBottom, onScroll }
}

interface ScreenProps {
  scrollRef: RefObject<HTMLDivElement | null>
  inputRef: RefObject<HTMLDivElement | null> // focussed by a click anywhere
  onScroll: () => void
  className?: string
  style?: CSSProperties
  footer?: ReactNode // stays at the bottom, below the scrolling content
  children: ReactNode
}

// full screen text output on top of the app
export function Screen({
  scrollRef,
  inputRef,
  onScroll,
  className = "",
  style,
  footer,
  children,
}: ScreenProps) {
  const screenRef = useRef<HTMLDivElement>(null)
  useBodyScrollLock()
  useVisualViewport(screenRef)
  const focusInput = () => {
    if (window.getSelection()?.toString()) return // allow copying output
    inputRef.current?.focus({ preventScroll: true })
  }
  return (
    <div
      ref={screenRef}
      // size container: cqh is relative to the visible height, also with an on-screen keyboard
      className={`fixed inset-0 z-40 @container-size flex flex-col bg-screen sm:[--padding-main:1.5rem] text-foreground whitespace-pre-wrap wrap-break-word cursor-text ${className}`}
      style={style}
      onClick={focusInput}
    >
      <div
        ref={scrollRef}
        // no scroll anchoring: it would keep the focussed prompt in place when output above it is expanded
        className="flex-1 min-h-0 overflow-y-auto [overflow-anchor:none] p-main"
        onScroll={onScroll}
      >
        {children}
      </div>
      {footer && <div className="shrink-0 px-(--padding-main) pb-(--padding-main)">{footer}</div>}
    </div>
  )
}

// only the part that is not covered by an on-screen keyboard: iOS doesn't resize the page for it
function useVisualViewport(ref: RefObject<HTMLDivElement | null>) {
  useEffect(() => {
    const viewport = window.visualViewport
    const el = ref.current
    if (!viewport || !el) return
    const update = () => {
      if (viewport.scale > 1.01) return // zoomed in by the user
      el.style.top = `${viewport.offsetTop}px`
      el.style.height = `${viewport.height}px`
    }
    update()
    viewport.addEventListener("resize", update)
    viewport.addEventListener("scroll", update)
    return () => {
      viewport.removeEventListener("resize", update)
      viewport.removeEventListener("scroll", update)
    }
  }, [ref])
}

function useBodyScrollLock() {
  useEffect(() => {
    document.body.classList.add("overflow-hidden")
    return () => document.body.classList.remove("overflow-hidden")
  }, [])
}
