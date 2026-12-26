import { files } from "./files"
import { askQuestion } from "./questions"

// Private data, untrusted content and a way to send data out: with all three, hidden instructions in a file or web page
// can leak data. So once a chat has had files of the user, nothing is sent without asking. In code, not up to the model

const ONCE = "Once"
const FOR_CHAT = "For this chat"
const NO = "No"

const allowed = new Set<string>() // scopes, for the current chat

/** For a new chat */
export const resetPermissions = () => allowed.clear()

interface AccessRequest {
  scope: string // what "For this chat" allows
  text: string // the question
  canAllowOnce?: boolean
  signal?: AbortSignal
}

// Anything but the exact options is a no. Without a UI, askQuestion throws
async function isAllowed({ scope, text, canAllowOnce, signal }: AccessRequest) {
  if (!files.hasUserFiles || allowed.has(scope)) return true
  const options = canAllowOnce ? [ONCE, FOR_CHAT, NO] : [FOR_CHAT, NO]
  const answer = await askQuestion({ text, options, isChoice: true }, signal)
  if (answer === FOR_CHAT) allowed.add(scope)
  return answer === FOR_CHAT || (!!canAllowOnce && answer === ONCE)
}

interface NetworkRequest {
  host: string
  service: string // the hosts that "For this chat" allows, e.g. wikipedia.org for all languages
  query: string // everything in the request that the model has written, except for the host
}

/** Throws if the user declines. The model reads the error. */
export async function checkNetworkAccess(
  { host, service, query }: NetworkRequest,
  signal?: AbortSignal,
) {
  const text = `Send this query to ${host}? It could contain something from your files:\n${quote(query)}`
  if (await isAllowed({ scope: service, text, canAllowOnce: true, signal })) return
  throw new Error(
    `the user doesn't allow requests to ${host}. Don't try again, go on without it and tell the user what is missing`,
  )
}

/** For models that don't run on this computer. Throws if the user declines, nothing may be sent then. */
export async function checkCloudAccess(modelName: string, signal?: AbortSignal) {
  const text = `${modelName} runs in Ollama's cloud. Send this chat to it, incl. content of your files?`
  if (await isAllowed({ scope: "ollama-cloud", text, signal })) return
  throw new Error(`not sent to ${modelName}, it runs in the cloud. /model switches to a local one`)
}

// also shows line breaks and invisible characters: they could hide data
const quote = (text: string) =>
  JSON.stringify(text).replace(
    /[\p{Cf}\p{Zl}\p{Zp}]/gu,
    (char) => `\\u{${char.codePointAt(0)!.toString(16)}}`,
  )
