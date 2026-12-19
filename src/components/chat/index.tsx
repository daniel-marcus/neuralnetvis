"use client"

import { lazy, Suspense } from "react"
import { usePathname } from "next/navigation"
import { CHAT_PATH } from "../terminal"

const ChatView = lazy(() => import("./chat-view").then((m) => ({ default: m.ChatView })))

/** LLM chat with tools on /chat. Rendered in App as the terminal, loaded only when needed */
export function Chat() {
  const pathname = usePathname()
  if (pathname !== CHAT_PATH) return null
  return (
    <Suspense fallback={<div className="fixed inset-0 z-40 bg-background" />}>
      <ChatView />
    </Suspense>
  )
}
