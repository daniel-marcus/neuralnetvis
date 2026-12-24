import { expect, test } from "vitest"
import { useGlobalStore } from "@/store"
import { showQuestion } from "./question"

const getQuestion = () => useGlobalStore.getState().chat.question
const question = { text: "Where?", options: ["Berlin", "Bonn"] }

test("is shown until it is answered", async () => {
  const promise = showQuestion(question, new AbortController().signal)
  expect(getQuestion()).toMatchObject(question)
  getQuestion()!.answer("Cologne")
  expect(await promise).toBe("Cologne")
  expect(getQuestion()).toBeUndefined()
})

test("is closed when the answer is stopped", async () => {
  const controller = new AbortController()
  const promise = showQuestion(question, controller.signal)
  controller.abort()
  await expect(promise).rejects.toThrow("interrupted")
  expect(getQuestion()).toBeUndefined()
  await expect(showQuestion(question, controller.signal)).rejects.toThrow("interrupted")
  expect(getQuestion()).toBeUndefined()
})
