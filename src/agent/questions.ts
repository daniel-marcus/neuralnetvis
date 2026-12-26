// Questions to the user, of the model (ask_user) or before something is sent (see permissions.ts). How they are shown and answered is up to the UI, see onQuestion

export interface Question {
  text: string
  options: string[] // suggested answers, the user can also answer with something else
  isChoice?: boolean // only the options are valid answers
}

// Resolves with the answer, rejects if the signal is aborted
type QuestionHandler = (question: Question, signal?: AbortSignal) => Promise<string>

let handler: QuestionHandler | undefined

export function onQuestion(newHandler?: QuestionHandler) {
  handler = newHandler
}

export async function askQuestion(question: Question, signal?: AbortSignal) {
  if (!handler) throw new Error("the user can't be asked here")
  return handler(question, signal)
}
