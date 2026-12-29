import type { ChatFormat } from "./chat-format"

const TEXT_BORDER = "<|endoftext|>" // start and end

// Base models without a chat template: they continue the text of the user. prefix: before each text, as in the
// training data
const createCompletionFormat = (prefix = ""): ChatFormat => ({
  isCompletion: true,
  renderSystem: () => TEXT_BORDER + prefix,
  renderMessage: ({ content }) => content,
  answerStart: "",
  parseToolCalls: () => ({ calls: [] }),
  end: TEXT_BORDER,
})

// as Gpt2Tokenizer and TinyStoriesTokenizer for the text area
export const gpt2Format = createCompletionFormat()
export const tinyStoriesFormat = createCompletionFormat("\n")
