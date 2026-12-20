export interface TokenCodec {
  encode: (text: string) => number[] // special tokens in the text are encoded as such
  decode: (tokens: number[]) => string // incl. special tokens
}

// response: tokenizer.json as it is, see Lfm2ChatTokenizer for the text area
export async function loadCodec(response: Response | Promise<Response>): Promise<TokenCodec> {
  const [{ Tokenizer }, res] = await Promise.all([import("@huggingface/tokenizers"), response])
  if (!res.ok) throw new Error(`can't load the tokenizer (status ${res.status})`)
  const tokenizer = new Tokenizer(await res.json(), {})
  const options = { clean_up_tokenization_spaces: false, skip_special_tokens: false }
  return {
    encode: (text) => tokenizer.encode(text, { add_special_tokens: false }).ids,
    decode: (tokens) => (tokens.length ? tokenizer.decode(tokens, options) : ""),
  }
}

const REPLACEMENT_CHAR = "\uFFFD"
const MAX_CHAR_TOKENS = 4 // UTF-8: max. 4 bytes per character

// decodes token by token: the tokens of a character (e.g. an emoji) are kept until it is complete
export class StreamDecoder {
  private pending: number[] = []

  constructor(private codec: TokenCodec) {}

  push(token: number) {
    this.pending.push(token)
    const text = this.codec.decode(this.pending)
    const isIncomplete = text.endsWith(REPLACEMENT_CHAR) && this.pending.length < MAX_CHAR_TOKENS
    if (isIncomplete) return ""
    this.pending = []
    return text
  }

  // the rest, if the text ends within a character
  flush() {
    const text = this.codec.decode(this.pending)
    this.pending = []
    return text
  }
}
