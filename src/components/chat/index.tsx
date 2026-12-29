"use client"

import { lazy, Suspense } from "react"
import { usePathname } from "next/navigation"
import { CHAT_PATH } from "../terminal"
import { useKeepModel, useSplitModel } from "./split"
import { SplitBar } from "./split-bar"

const ChatView = lazy(() => import("./chat-view").then((m) => ({ default: m.ChatView })))

/** LLM chat with tools on /chat. Rendered in App as the terminal, loaded only when needed */
export function Chat() {
  const pathname = usePathname()
  const splitModel = useSplitModel()
  const isSplit = !!splitModel
  useKeepModel()
  if (pathname !== CHAT_PATH && !isSplit) return null
  return (
    <>
      <Suspense
        fallback={
          <div
            className={`fixed inset-0 z-40 bg-screen ${isSplit ? "right-[calc(100%-var(--split))]!" : ""}`}
          />
        }
      >
        <ChatView splitModel={splitModel} />
      </Suspense>
      {isSplit && <SplitBar />}
    </>
  )
}
