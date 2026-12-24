import { useGlobalStore } from "@/store"
import type { Question } from "@/agent/questions"

/** Shows the question at the prompt (see ChatDock) until it is answered or the signal is aborted. */
export function showQuestion(question: Question, signal?: AbortSignal) {
  const { update } = useGlobalStore.getState().chat
  return new Promise<string>((resolve, reject) => {
    const close = () => {
      signal?.removeEventListener("abort", onAbort)
      update({ question: undefined })
    }
    const onAbort = () => {
      close()
      reject(new Error("interrupted"))
    }
    if (signal?.aborted) return onAbort()
    signal?.addEventListener("abort", onAbort)
    const answer = (text: string) => {
      close()
      resolve(text)
    }
    update({ question: { ...question, answer } })
  })
}
