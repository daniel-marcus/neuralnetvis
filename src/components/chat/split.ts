import { useEffect } from "react"
import { usePathname, useSearchParams } from "next/navigation"
import { useGlobalStore, useSceneStore } from "@/store"
import { BROWSER_MODELS, getBrowserModel, type BrowserModel } from "@/store/chat"
import { getDsPath } from "@/data/dataset"
import { datasets } from "@/data/datasets"
import { hasPlaceholders } from "@/model/packed/placeholder"
import { keepSharedModel } from "@/model/shared-model"
import { CHAT_PATH } from "../terminal"
import { loadModel } from "./session"

// Prototype: e.g. /play/lfm3?split=1 shows the chat next to the scene, which shows what the model computes for the
// answers. For all models that run in the browser

// path of the scene -> model
const sceneModels = new Map(
  BROWSER_MODELS.flatMap((model) => {
    const dsDef = datasets.find((d) => d.model?.key === model.key)
    return dsDef ? [[getDsPath(dsDef), model] as const] : []
  }),
)

export function getSplitUrl({ key }: BrowserModel) {
  const path = [...sceneModels].find(([, model]) => model.key === key)?.[0]
  return path && `${path}?split=1`
}

// the model of chat and scene, undefined: no split view
export function useSplitModel() {
  const pathname = usePathname()
  const isSplit = useSearchParams().get("split") === "1"
  return isSplit ? sceneModels.get(pathname) : undefined
}

export const useIsSplit = () => !!useSplitModel()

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
  const sceneKey = sceneModels.get(pathname)?.key
  const chatKey = useGlobalStore(({ chat }) => getBrowserModel(chat.modelName)?.key)
  const hasSession = useGlobalStore(({ chat }) => chat.model.status !== "none")
  const isChat = pathname === CHAT_PATH
  useEffect(() => {
    if (isChat && !hasSession) return // not known yet, the name can be an old one: no change
    keepSharedModel(isChat ? chatKey : sceneKey)
  }, [isChat, hasSession, chatKey, sceneKey])
}
