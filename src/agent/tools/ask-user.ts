import { askQuestion } from "../questions"
import type { BuiltInTool } from "./types"

// Small models tend to write the next question as text. Measured with LFM3-1.7B: helps more than the description
const NEXT_NOTE =
  "(Go on with this choice. If your next step is another question with options, call ask_user again, don't write it as text)"

export const askUser: BuiltInTool = {
  name: "ask_user",
  description:
    "Ask the user a question with options to choose from and wait for the answer. Always use it instead of listing the options in your answer",
  needsLargeContext: true,
  parameters: {
    type: "object",
    properties: {
      question: { type: "string", description: "A single, short question" },
      options: {
        type: "array",
        items: { type: "string" },
        description: "2-4 short answers to choose from. The user can also type another one",
      },
    },
    required: ["question", "options"],
  },
  run: async ({ question, options }, signal) => {
    const text = String(question ?? "").trim()
    if (!text) throw new Error("question is missing")
    const answer = await askQuestion({ text, options: getOptions(options) }, signal)
    return `${answer}\n${NEXT_NOTE}`
  },
}

function getOptions(options: unknown) {
  const isValid =
    Array.isArray(options) && options.every((o) => o !== null && typeof o !== "object")
  if (!isValid) throw new Error("options has to be a list of strings")
  const unique = [...new Set(options.map((o) => String(o).trim()).filter(Boolean))]
  if (unique.length < 2) {
    throw new Error("at least 2 options are needed, ask open questions in your answer instead")
  }
  return unique
}
