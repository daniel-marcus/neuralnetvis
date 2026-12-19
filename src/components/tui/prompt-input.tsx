import { useEffect, useRef, useState } from "react"
import type { KeyboardEvent, ReactNode, RefObject } from "react"

export interface Completion {
  completed: string // the new line
  options?: string[] // several matches: shown to the user
}

interface PromptInputProps {
  inputRef: RefObject<HTMLDivElement | null>
  label: ReactNode // before the input
  ariaLabel: string
  history: string[] // previous inputs, oldest first
  isBusy?: boolean // Enter does nothing and ^C keeps the line: typing ahead
  onSubmit: (value: string) => string | void // returns the next line, e.g. to edit it (default: empty)
  onInterrupt: (value: string) => void // ^C
  onClear?: () => void // ^L
  onActivity: () => void // typing and handled keys, e.g. to scroll to the prompt
  complete?: (value: string) => Completion // Tab
  onOptions?: (value: string, options: string[]) => void
}

// a line of text with a block cursor, history and shell shortcuts
export function PromptInput({
  inputRef,
  label,
  ariaLabel,
  history,
  isBusy,
  onSubmit,
  onInterrupt,
  onClear,
  onActivity,
  complete,
  onOptions,
}: PromptInputProps) {
  const [value, setValue] = useState("")
  const [caret, setCaret] = useState(0)
  const [isFocused, setIsFocused] = useState(true)
  const histIdx = useRef<number | null>(null) // position while browsing the history
  const draft = useRef("") // typed line before browsing the history

  // the editable element is uncontrolled: read from / write to the DOM directly
  const readInput = () => {
    const el = inputRef.current
    if (!el) return
    const text = el.textContent ?? ""
    const newValue = text.replace(/\r?\n/g, " ") // e.g. pasted multi-line text
    if (newValue !== text) return setInput(newValue)
    setValue(newValue)
    setCaret(getCaret(el) ?? newValue.length)
  }

  const setInput = (newValue: string) => {
    setValue(newValue)
    setCaret(newValue.length)
    const el = inputRef.current
    if (!el) return
    el.textContent = newValue
    placeCaret(el, newValue.length)
  }

  const reset = () => {
    histIdx.current = null
    setInput("")
  }

  useEffect(onActivity, [value, onActivity])

  useEffect(() => {
    const el = inputRef.current
    el?.focus({ preventScroll: true })
    const onSelectionChange = () => {
      if (!el || document.activeElement !== el) return
      const pos = getCaret(el)
      if (pos !== null) setCaret(pos)
    }
    document.addEventListener("selectionchange", onSelectionChange)
    return () => document.removeEventListener("selectionchange", onSelectionChange)
  }, [inputRef])

  const browseHistory = (dir: -1 | 1) => {
    if (!history.length) return
    const curr = histIdx.current
    if (curr === null && dir === 1) return
    if (curr === null) draft.current = value
    const next = (curr ?? history.length) + dir
    if (next < 0) return
    if (next >= history.length) {
      histIdx.current = null
      setInput(draft.current)
    } else {
      histIdx.current = next
      setInput(history[next])
    }
  }

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const action = getKeyAction(e)
    if (!action) return
    e.preventDefault()
    onActivity()
    action()
  }

  const getKeyAction = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.nativeEvent.isComposing) return // e.g. confirming an IME candidate
    if (e.key === "Enter") {
      return () => {
        if (isBusy) return
        reset()
        const nextLine = onSubmit(value)
        if (nextLine) setInput(nextLine)
      }
    }
    if (e.key === "ArrowUp") return () => browseHistory(-1)
    if (e.key === "ArrowDown") return () => browseHistory(1)
    if (e.key === "Tab") {
      return () => {
        if (!complete) return
        const { completed, options } = complete(value)
        if (options) onOptions?.(value, options)
        if (completed !== value) setInput(completed)
      }
    }
    if (!e.ctrlKey) return
    if (e.key === "c") {
      return () => {
        onInterrupt(value)
        if (!isBusy) reset()
      }
    }
    if (e.key === "l") return onClear
    if (e.key === "u") return () => setInput(value.slice(caret))
  }

  const before = value.slice(0, caret)
  const atCaret = value[caret] ?? " "
  const after = value.slice(caret + 1)
  return (
    <div className="relative">
      {label}
      <span className="text-white">
        {before}
        <span className="relative">
          {atCaret}
          <span
            key={`${value}-${caret}`} // keep the cursor solid while typing
            aria-hidden
            className={`absolute inset-0 ${
              isFocused
                ? "bg-foreground mix-blend-difference animate-blink [animation-delay:500ms] motion-reduce:animate-none"
                : "outline outline-foreground -outline-offset-1"
            }`}
          />
        </span>
        {after}
      </span>
      {/* hidden editable div instead of input/textarea: password managers (e.g. the iCloud Passwords
          extension) offer AutoFill on any form field, regardless of autoComplete="off" */}
      <div
        ref={inputRef}
        contentEditable="plaintext-only"
        suppressContentEditableWarning
        role="textbox"
        aria-label={ariaLabel}
        className="absolute inset-0 opacity-0 text-base whitespace-pre overflow-hidden caret-transparent cursor-text outline-none"
        onInput={() => {
          histIdx.current = null
          readInput()
        }}
        onKeyDown={onKeyDown}
        onFocus={() => setIsFocused(true)}
        onBlur={() => setIsFocused(false)}
        autoCapitalize="off"
        autoCorrect="off"
        spellCheck={false}
        inputMode="text"
        enterKeyHint="go"
      />
    </div>
  )
}

// caret position as text offset within the element (null if the selection is outside)
function getCaret(el: HTMLElement) {
  const sel = window.getSelection()
  if (!sel?.rangeCount || !sel.focusNode || !el.contains(sel.focusNode)) return null
  const range = document.createRange()
  range.selectNodeContents(el)
  range.setEnd(sel.focusNode, sel.focusOffset)
  return range.toString().length
}

function placeCaret(el: HTMLElement, pos: number) {
  if (document.activeElement !== el) return
  const sel = window.getSelection()
  const range = document.createRange()
  const node = el.firstChild
  if (node?.nodeType === Node.TEXT_NODE)
    range.setStart(node, Math.min(pos, node.textContent?.length ?? 0))
  else range.setStart(el, 0)
  range.collapse(true)
  sel?.removeAllRanges()
  sel?.addRange(range)
}
