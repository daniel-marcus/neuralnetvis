import { useEffect } from "react"
import { usePathname, useSearchParams } from "next/navigation"
import { useGlobalStore, useSceneStore } from "@/store"
import { getBrowserModel } from "@/store/chat"
import { getModelDef } from "@/model/models"
import { hasPlaceholders } from "@/model/packed/placeholder"
import { keepSharedModels } from "@/model/shared-model"
import { CHAT_PATH } from "../terminal"
import { loadModel } from "./session"

// Prototype: /play/lfm3?split=1 shows the chat next to the scene, which shows what the model computes for the answers
const SCENE_PATH = "/play/lfm3"
export const SPLIT_URL = `${SCENE_PATH}?split=1`

export function useIsSplit() {
  const pathname = usePathname()
  const isSplit = useSearchParams().get("split") === "1"
  return isSplit && pathname === SCENE_PATH
}

// the scene has loaded the model (with its button): the chat uses it, too
export function useSceneSession(isSplit: boolean) {
  const model = useSceneStore((s) => s.model)
  const isLoaded = useSceneStore((s) => s.modelLoadState === "full")
  useEffect(() => {
    if (isSplit && isLoaded && model && !hasPlaceholders(model)) void loadModel()
  }, [isSplit, model, isLoaded])
}

// The model of the scene stays in memory when the view changes, but not if the chat uses another one
export function useKeepModel() {
  const pathname = usePathname()
  const usesOther = useGlobalStore(({ chat }) => {
    const browserModel = getBrowserModel(chat.modelName)
    const isShared = !!browserModel && !!getModelDef(browserModel.key)?.unloadOnClose
    return chat.model.status !== "none" && !isShared // none: no session yet, the name can be an old one
  })
  const isKept = pathname === SCENE_PATH || (pathname === CHAT_PATH && !usesOther)
  useEffect(() => {
    if (!isKept) return
    keepSharedModels(true)
    return () => keepSharedModels(false)
  }, [isKept])
}
