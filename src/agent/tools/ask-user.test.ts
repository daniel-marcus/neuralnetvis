import { afterEach, expect, it, vi } from "vitest"
import { onQuestion } from "../questions"
import { askUser } from "./ask-user"

afterEach(() => onQuestion(undefined))

it("returns the answer of the user", async () => {
  const handler = vi.fn(async () => "Berlin")
  onQuestion(handler)
  const { signal } = new AbortController()
  const args = { question: " Where? ", options: ["Berlin", " Bonn", "Berlin", "", 3] }
  expect(await askUser.run(args, signal)).toMatch(/^Berlin\n\(.*call ask_user again/)
  expect(handler).toHaveBeenCalledWith({ text: "Where?", options: ["Berlin", "Bonn", "3"] }, signal)
})

it("needs something to choose from", async () => {
  for (const options of [[], ["Berlin"], ["Berlin", "Berlin ", ""]]) {
    await expect(askUser.run({ question: "Where?", options })).rejects.toThrow("at least 2 options")
  }
})

it("rejects invalid arguments", async () => {
  await expect(askUser.run({})).rejects.toThrow("question is missing")
  for (const options of [undefined, "a, b", { a: 1 }, [{ label: "a" }]]) {
    await expect(askUser.run({ question: "Where?", options })).rejects.toThrow("list of strings")
  }
})

it("fails without a UI", async () => {
  await expect(askUser.run({ question: "Where?", options: ["a", "b"] })).rejects.toThrow(
    "can't be asked",
  )
})
