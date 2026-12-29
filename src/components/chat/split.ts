import { useEffect, useSyncExternalStore } from "react"
import { usePathname } from "next/navigation"
import { useSceneStore } from "@/store"
import { hasPlaceholders } from "@/model/packed/placeholder"
import { closeSession, openSceneSession } from "./session"

// Prototype: /play/lfm3?split=1 shows the chat next to the scene, which shows what the model computes for the answers
const SPLIT_PATH = "/play/lfm3"

const subscribe = () => () => {} // only from the URL when the page is opened

const isSplitUrl = () => new URLSearchParams(window.location.search).get("split") === "1"

export function useIsSplit() {
  const pathname = usePathname()
  const isSplit = useSyncExternalStore(subscribe, isSplitUrl, () => false)
  return isSplit && pathname === SPLIT_PATH
}

// The chat uses the model of the scene. Has to be called before useModel: closes the session before the model is disposed
export function useSceneSession(isSplit: boolean) {
  const model = useSceneStore((s) => s.model)
  const isLoaded = useSceneStore((s) => s.modelLoadState === "full")
  useEffect(() => {
    if (!isSplit || !model || !isLoaded || hasPlaceholders(model)) return
    void openSceneSession(model)
    return closeSession
  }, [isSplit, model, isLoaded])
}
