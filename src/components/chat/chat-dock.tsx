import { useEffect, useRef, useState, type RefObject } from "react"
import { useRouter } from "next/navigation"
import { addUserFile, findMentions } from "@/agent/attachments"
import { files } from "@/agent/files"
import { useGlobalStore } from "@/store"
import { isEditable } from "@/utils/key-command"
import { CHAT_PATH, TERMINAL_PATH } from "../terminal"
import {
  getOptionId,
  PromptInput,
  SelectList,
  Spinner,
  useFrame,
  type PromptHandle,
  type SelectOption,
} from "../tui"
import { getActiveTools } from "./active-tools"
import { getMenu, Hint, runCommand, type Navigation } from "./commands"
import { DropZone } from "./drop-zone"
import { getMentionMenu } from "./mention-menu"
import { loadModel, sendMessage, stop } from "./session"
import { getSplitUrl, useIsSplit } from "./split"
import {
  canThink,
  getBrowserModel,
  getChatOptions,
  isCompletionModel,
  type BrowserModel,
} from "@/store/chat"

const MENU_ID = "chat-menu"

const getChat = () => useGlobalStore.getState().chat

interface ChatDockProps {
  inputRef: RefObject<HTMLDivElement | null>
  onSubmitted: () => void
}

// Prompt and status line, with the options of the commands and all messages that are not part of the conversation
export function ChatDock({ inputRef, onSubmitted }: ChatDockProps) {
  const { history, isRunning, model, panel, notice, question, update, addHistory } = useGlobalStore(
    (s) => s.chat,
  )
  const promptRef = useRef<PromptHandle>(null)
  const [input, setInput] = useState("")
  const [caret, setCaret] = useState(0)
  const [isSuggesting, setIsSuggesting] = useState(false) // while typing, not in the history
  const [selected, setSelected] = useState<string>() // default: see getMenu
  const router = useRouter()

  const mentionMenu = isSuggesting && !panel ? getMentionMenu(input, caret) : undefined
  const menu = mentionMenu ?? (panel || isSuggesting ? getMenu(input, panel) : undefined)
  const openQuestion = menu ? undefined : question // a menu covers it
  const options: SelectOption[] =
    menu?.options ?? openQuestion?.options.map((value) => ({ value })) ?? []
  const foundIdx = options.findIndex((o) => o.value === selected)
  const isTypedAnswer = !!openQuestion && !!input.trim() // instead of an option
  const selectedIdx = isTypedAnswer ? -1 : foundIdx >= 0 ? foundIdx : (menu?.defaultIdx ?? 0)

  const command = menu?.command
  const onOpen = menu?.onOpen
  // oxlint-disable-next-line react/exhaustive-effect-dependencies -- call it for every opened command
  useEffect(() => onOpen?.(), [command, onOpen])

  useEffect(() => () => getChat().update({ panel: undefined, notice: undefined }), [])

  const isMessage = !panel && !input.startsWith("/")

  const isSplit = useIsSplit()
  const exit = () => router.push(TERMINAL_PATH)
  const toggleSplit = (current: BrowserModel) =>
    router.push((!isSplit && getSplitUrl(current)) || CHAT_PATH)
  const navigation = { exit, toggleSplit }

  const onChange = (value: string, isTyped: boolean) => {
    setInput(value)
    setIsSuggesting(isTyped)
    setSelected(undefined)
    if (isTyped && notice) update({ notice: undefined })
    if (panel && value.startsWith("/")) update({ panel: undefined }) // another command
  }

  const closeMenu = () => {
    if (!menu) return false
    if (panel) {
      update({ panel: undefined })
      promptRef.current?.setInput("") // the filter
    }
    setIsSuggesting(false)
    return true
  }

  const onSubmit = (value: string) => {
    update({ notice: undefined })
    onSubmitted()
    return submit(value, navigation)
  }

  const insertMention = (path: string) => {
    if (!mentionMenu) return
    const { start, end } = mentionMenu.range
    const isSpaceNext = input[end] === " "
    promptRef.current?.replace({ start, end: isSpaceNext ? end + 1 : end }, `@${path} `)
  }

  const pick = ({ value }: SelectOption) => {
    if (mentionMenu) return insertMention(value)
    if (openQuestion) {
      setSelected(undefined)
      update({ notice: undefined })
      onSubmitted()
      return openQuestion.answer(value)
    }
    const line = command ? `${command} ${value}` : value
    setSelected(value)
    update({ notice: undefined })
    if (menu?.staysOpen) return void runCommand(line, navigation)
    if (!panel) addHistory(line)
    update({ panel: undefined })
    promptRef.current?.setInput("")
    onSubmitted()
    const nextLine = runCommand(line, navigation)
    if (nextLine) promptRef.current?.setInput(nextLine)
  }

  const complete = ({ value }: SelectOption) => {
    if (mentionMenu) return insertMention(value)
    if (panel) return // the input is only the filter
    if (openQuestion) return promptRef.current?.setInput(value) // to edit it
    promptRef.current?.setInput(command ? `${command} ${value} ` : `${value} `)
    setIsSuggesting(true)
  }

  const getKeyAction = (key: string) => {
    if ((!menu && !openQuestion) || isTypedAnswer) return
    const option = options[selectedIdx]
    const move = (step: number) => () =>
      setSelected(options.at((selectedIdx + step) % options.length)?.value)
    if (key === "ArrowUp") return move(-1)
    if (key === "ArrowDown") return move(1)
    if (key === "Enter") return () => option && pick(option)
    if (key === "Tab") return () => option && complete(option)
  }

  const onDrop = async (dropped: File[]) => {
    closeMenu()
    const { mentions, errors } = await addFiles(dropped)
    if (mentions.length) promptRef.current?.insertWord(mentions.join(" "))
    update({ notice: errors.length ? errors : undefined })
  }

  const onInterrupt = (value: string) => {
    if (!closeMenu() && !stop() && !value) exit()
  }

  useWindowKeyDown((e) => {
    // wherever the focus is. Never leaves the chat, unlike ^C
    if (e.key === "Escape" && !e.isComposing) {
      if (closeMenu() || stop()) e.preventDefault()
      else if (notice) update({ notice: undefined })
      return
    }
    // the prompt handles ^C itself, if it is focussed
    if (!e.ctrlKey || e.metaKey || e.altKey || e.key !== "c" || e.repeat) return
    // Ctrl+C is copy on Windows/Linux
    if (isEditable(document.activeElement) || window.getSelection()?.toString()) return
    e.preventDefault()
    onInterrupt("")
  })

  return (
    <>
      <DropZone onDrop={(dropped) => void onDrop(dropped)} />
      {menu ? (
        <div className="pt-[0.5lh]">
          <SelectList
            id={MENU_ID}
            ariaLabel={mentionMenu ? "Files" : (command ?? "Commands")}
            options={options}
            selectedIdx={selectedIdx}
            onSelect={(option) => setSelected(option.value)}
            onPick={pick}
          />
          {menu.footer && (
            <div>
              <Hint>{menu.footer}</Hint>
            </div>
          )}
          <Hint>
            ↑/↓ select · Enter {menu.staysOpen ? "switches on/off" : "picks"} · Esc closes
          </Hint>
        </div>
      ) : (
        <>
          {notice && (
            <div className="pt-[0.5lh] max-h-[40cqh] overflow-y-auto">
              {notice.map((line, i) => (
                <div key={i} className="min-h-lh">
                  {line}
                </div>
              ))}
            </div>
          )}
          {openQuestion && (
            <div className="pt-[0.5lh]">
              <div className="text-white whitespace-pre-wrap wrap-break-word max-h-[20cqh] overflow-y-auto">
                {openQuestion.text}
              </div>
              <SelectList
                id={MENU_ID}
                ariaLabel={openQuestion.text}
                options={options}
                selectedIdx={selectedIdx}
                isWrapping
                onSelect={(option) => setSelected(option.value)}
                onPick={pick}
              />
              <Hint>{getQuestionHint(isTypedAnswer, openQuestion.isChoice)} · Esc stops</Hint>
            </div>
          )}
          <ModelStatus />
        </>
      )}
      <div className="my-[0.5lh] py-[0.25lh] border-y border-menu-border max-h-[40cqh] overflow-y-auto">
        <PromptInput
          ref={promptRef}
          inputRef={inputRef}
          label={<PromptLabel />}
          ariaLabel="Chat message"
          history={history}
          isMultiline
          isBusy={(isRunning && !question) || model.status === "loading" || model.status === "none"}
          isAllowedWhenBusy={(value) => value.trim().startsWith("/")}
          activeDescendant={options[selectedIdx] ? getOptionId(MENU_ID, selectedIdx) : undefined}
          onChange={onChange}
          onCaretChange={setCaret}
          highlights={isMessage ? findMentions(input, files) : undefined}
          getKeyAction={getKeyAction}
          onSubmit={onSubmit}
          onInterrupt={onInterrupt}
        />
      </div>
      <StatusLine />
    </>
  )
}

function getQuestionHint(isTyped: boolean, isChoice?: boolean) {
  if (isTyped) return isChoice ? "clear the input to select an option" : "Enter sends your answer"
  return `↑/↓ select · Enter picks${isChoice ? "" : " · or type another answer"}`
}

const PromptLabel = () => <span className="text-marker font-bold">{"> "}</span>

async function addFiles(dropped: File[]) {
  const mentions: string[] = []
  const errors: string[] = []
  for (const file of dropped) {
    try {
      const { path } = await addUserFile(files, file)
      mentions.push(`@${path}`)
    } catch (e) {
      // DOMException: can't be read, e.g. a folder
      const isUnreadable = e instanceof DOMException || !(e instanceof Error)
      errors.push(isUnreadable ? `can't read ${file.name}` : e.message)
    }
  }
  return { mentions, errors }
}

// returns the next input line, if any
function submit(value: string, navigation: Navigation): string | void {
  const { model, question, notify, addHistory } = getChat()
  const input = value.trim()
  if (input) addHistory(input)
  if (input.startsWith("/")) return runCommand(input, navigation)
  if (question) {
    if (!input) return
    const option = question.options.find((o) => o.toLowerCase() === input.toLowerCase())
    if (option || !question.isChoice) return question.answer(option ?? input)
    notify(<Hint>pick one of the options, or type it</Hint>)
    return value
  } else if (model.status === "ready") {
    if (input) void sendMessage(input)
  } else if (model.status === "confirm" || model.status === "error") {
    if (["", "y", "yes"].includes(input.toLowerCase())) void loadModel()
    else if (["n", "no"].includes(input.toLowerCase())) navigation.exit()
    else {
      notify(<Hint>load the model first</Hint>)
      return value
    }
  }
}

function useWindowKeyDown(onKeyDown: (e: globalThis.KeyboardEvent) => void) {
  const latest = useRef(onKeyDown)
  useEffect(() => {
    latest.current = onKeyDown
  })
  useEffect(() => {
    const listener = (e: globalThis.KeyboardEvent) => latest.current(e)
    window.addEventListener("keydown", listener)
    return () => window.removeEventListener("keydown", listener)
  }, [])
}

function ModelStatus() {
  const model = useGlobalStore((s) => s.chat.model)
  const modelName = useGlobalStore((s) => s.chat.modelName)
  if (model.status === "ready") return null
  if (model.status === "unsupported") {
    return (
      <div>
        {modelName} needs WebGPU, which is not available in this browser.{" "}
        <Hint>/model can also look for the models of a local Ollama server</Hint>
      </div>
    )
  }
  if (model.status === "confirm") {
    const browserModel = getBrowserModel(modelName)
    return (
      <div>
        Load {modelName}?{" "}
        {browserModel && (
          <Hint>
            {browserModel.downloadSize} download (once), ~{browserModel.gpuMemory} of GPU
            memory{" "}
          </Hint>
        )}
        [Y/n]
      </div>
    )
  }
  if (model.status === "error") {
    return (
      <div>
        Loading {modelName} failed: {model.message} <br />
        Try again? <Hint>/model switches to another one</Hint> [Y/n]
      </div>
    )
  }
  const { loadedBytes = 0, totalBytes = 0 } = model.status === "loading" ? model : {}
  return <LoadingLine name={modelName} loadedBytes={loadedBytes} totalBytes={totalBytes} />
}

const toMb = (bytes: number) => (bytes / 1e6).toFixed(0)

interface LoadingLineProps {
  name: string
  loadedBytes: number
  totalBytes: number
}

function LoadingLine({ name, loadedBytes, totalBytes }: LoadingLineProps) {
  const frame = useFrame(true)
  const isDownloading = loadedBytes < totalBytes
  return (
    <div>
      <Spinner frame={frame} /> loading <span className="text-white">{name}</span>
      {isDownloading && ` ${toMb(loadedBytes)}/${toMb(totalBytes)} MB`} <Hint>Esc to cancel</Hint>
    </div>
  )
}

function StatusLine() {
  const modelName = useGlobalStore((s) => s.chat.modelName)
  const contextLength = useGlobalStore((s) => s.chat.contextLength)
  const contextTokens = useGlobalStore((s) => s.chat.contextTokens)
  const toolSwitches = useGlobalStore((s) => s.chat.toolSwitches)
  const systemPrompt = useGlobalStore((s) => s.chat.systemPrompt)
  const folderName = useGlobalStore((s) => s.chat.folderName)
  const temperature = useGlobalStore((s) => getChatOptions(s.chat).temperature)
  const isThinkingOff = useGlobalStore(
    (s) => s.chat.options.thinking === false && canThink(s.chat.modelName),
  )
  const isCompletion = isCompletionModel(modelName)
  const numTools = getActiveTools(modelName, toolSwitches).length
  const parts = [
    modelName,
    `${contextTokens}${contextLength ? `/${contextLength}` : ""} tokens`,
    !isCompletion && `${numTools} ${numTools === 1 ? "tool" : "tools"}`,
    `temperature ${temperature}`,
    isThinkingOff && "thinking off",
    !isCompletion && systemPrompt && "system prompt",
    folderName && `folder ${folderName}`,
  ]
  return <Hint>{parts.filter(Boolean).join(" · ")}</Hint>
}
