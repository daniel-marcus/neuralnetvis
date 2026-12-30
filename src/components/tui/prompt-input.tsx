import { useEffect, useImperativeHandle, useRef, useState } from "react"
import { Highlighted, type TextRange } from "./highlighted"
import type { ClipboardEvent, KeyboardEvent, ReactNode, Ref, RefObject } from "react"

export interface Completion {
  completed: string // the new line
  options?: string[] // several matches: shown to the user
}

export interface PromptHandle {
  setInput: (value: string) => void
  insertWord: (word: string) => void // at the cursor, with spaces around it. Focusses the input
  replace: (range: TextRange, text: string) => void // the cursor is after the text then. Focusses, too
}

interface PromptInputProps {
  ref?: Ref<PromptHandle>
  inputRef: RefObject<HTMLDivElement | null>
  label: ReactNode // before the input
  ariaLabel: string
  history: string[] // previous inputs, oldest first
  isMultiline?: boolean // Shift+Enter starts a new line, pasted ones are kept
  isBusy?: boolean // Enter does nothing and ^C keeps the line: typing ahead
  isAllowedWhenBusy?: (value: string) => boolean // Enter submits these anyway
  activeDescendant?: string // id of the selected option, if the keys control a list
  onChange?: (value: string, isTyped: boolean) => void // isTyped: not set by a key or the history
  onCaretChange?: (caret: number) => void // also with a new value
  highlights?: TextRange[] // of the value
  getKeyAction?: (key: string) => (() => void) | undefined // takes precedence over the own ones
  onSubmit: (value: string) => string | void // returns the next line, e.g. to edit it (default: empty)
  onInterrupt: (value: string) => void // ^C
  onClear?: () => void // ^L
  onActivity?: () => void // typing and handled keys, e.g. to scroll to the prompt
  complete?: (value: string) => Completion // Tab
  onOptions?: (value: string, options: string[]) => void
}

// text with a block cursor, history and shell shortcuts
export function PromptInput({
  ref,
  inputRef,
  label,
  ariaLabel,
  history,
  isMultiline,
  isBusy,
  isAllowedWhenBusy,
  activeDescendant,
  onChange,
  onCaretChange,
  highlights,
  getKeyAction: getOuterKeyAction,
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
  const cursorRef = useRef<HTMLSpanElement>(null)
  const draft = useRef("") // typed line before browsing the history

  // the editable element is uncontrolled: read from / write to the DOM directly
  const readInput = () => {
    const el = inputRef.current
    if (!el) return
    const text = el.textContent ?? ""
    const newValue = isMultiline
      ? text.replace(/\n$/, "") // see setInput
      : text.replace(/\r?\n/g, " ") // e.g. pasted multi-line text
    if (!isMultiline && newValue !== text) return setInput(newValue)
    setValue(newValue)
    onChange?.(newValue, true)
    setCaret(getSelectionOffsets(el)?.caret ?? newValue.length)
  }

  const setInput = (newValue: string, newCaret = newValue.length) => {
    setValue(newValue)
    setCaret(newCaret)
    onChange?.(newValue, false)
    const el = inputRef.current
    if (!el) return
    // browsers don't render a line break at the very end: without a second one, the caret can't be
    // placed in the empty last line
    el.textContent = newValue.endsWith("\n") ? `${newValue}\n` : newValue
    placeCaret(el, newCaret)
  }

  // replaces the selection, if any
  const insertText = (text: string, isWord = false) => {
    const el = inputRef.current
    const { start, end } = (el && getSelectionOffsets(el)) ?? { start: caret, end: caret }
    histIdx.current = null
    const before = value.slice(0, start)
    const space = isWord && /\S$/.test(before) ? " " : ""
    const newStart = before + space + text + (isWord ? " " : "")
    setInput(newStart + value.slice(end), newStart.length)
    return newStart.length
  }

  const onPaste = (e: ClipboardEvent<HTMLDivElement>) => {
    const text = e.clipboardData.getData("text/plain").replace(/\r\n?/g, "\n")
    if (!isMultiline || !text.includes("\n")) return
    e.preventDefault() // browsers insert line breaks differently, e.g. as <br>
    insertText(text)
  }

  const reset = () => {
    histIdx.current = null
    setInput("")
  }

  const focusAt = (newCaret: number) => {
    const el = inputRef.current
    if (!el) return
    el.focus({ preventScroll: true })
    placeCaret(el, newCaret) // focus may have moved it
  }

  useImperativeHandle(ref, () => ({
    setInput: (newValue) => {
      histIdx.current = null
      setInput(newValue)
    },
    insertWord: (word) => focusAt(insertText(word, true)),
    replace: ({ start, end }, text) => {
      histIdx.current = null
      setInput(value.slice(0, start) + text + value.slice(end), start + text.length)
      focusAt(start + text.length)
    },
  }))

  // oxlint-disable-next-line react/exhaustive-effect-dependencies -- every new value is an activity
  useEffect(() => onActivity?.(), [value, onActivity])

  useEffect(() => onCaretChange?.(caret), [caret, onCaretChange])

  // the container may limit the height of several lines
  useEffect(() => {
    if (isMultiline) cursorRef.current?.scrollIntoView({ block: "nearest" })
    // oxlint-disable-next-line react/exhaustive-effect-dependencies -- follow the cursor
  }, [isMultiline, value, caret])

  useEffect(() => {
    const el = inputRef.current
    el?.focus({ preventScroll: true })
    const onSelectionChange = () => {
      if (!el || document.activeElement !== el) return
      const offsets = getSelectionOffsets(el)
      if (offsets) setCaret(offsets.caret)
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
    onActivity?.()
    action()
  }

  const getKeyAction = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.nativeEvent.isComposing) return // e.g. confirming an IME candidate
    const hasModifier = e.ctrlKey || e.metaKey || e.altKey
    const outerAction = hasModifier ? undefined : getOuterKeyAction?.(e.key)
    if (outerAction) return outerAction
    if (e.key === "Enter") {
      if (isMultiline && e.shiftKey) return () => insertText("\n")
      return () => {
        if (isBusy && !isAllowedWhenBusy?.(value)) return
        reset()
        const nextLine = onSubmit(value)
        if (nextLine) setInput(nextLine)
      }
    }
    // within several lines, the browser moves the caret
    if (e.key === "ArrowUp") {
      return value.slice(0, caret).includes("\n") ? undefined : () => browseHistory(-1)
    }
    if (e.key === "ArrowDown") {
      return value.slice(caret).includes("\n") ? undefined : () => browseHistory(1)
    }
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
  const isLineEnd = caret >= value.length || value[caret] === "\n"
  const atCaret = isLineEnd ? " " : value[caret]
  const after = value.slice(isLineEnd ? caret : caret + 1)
  return (
    <div className="relative">
      {label}
      <span className="text-white">
        <Highlighted text={before} ranges={highlights} />
        <span ref={cursorRef} className="relative">
          <Highlighted text={atCaret} ranges={highlights} offset={caret} />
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
        <Highlighted text={after} ranges={highlights} offset={value.length - after.length} />
      </span>
      {/* hidden editable div instead of input/textarea: password managers (e.g. the iCloud Passwords
          extension) offer AutoFill on any form field, regardless of autoComplete="off" */}
      <div
        ref={inputRef}
        contentEditable="plaintext-only"
        suppressContentEditableWarning
        role="textbox"
        aria-label={ariaLabel}
        aria-multiline={isMultiline}
        aria-activedescendant={activeDescendant}
        className="absolute inset-0 opacity-0 text-base whitespace-pre overflow-hidden caret-transparent cursor-text outline-none"
        onInput={() => {
          histIdx.current = null
          readInput()
        }}
        onKeyDown={onKeyDown}
        onPaste={onPaste}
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

// caret and selection as text offsets within the element (null if the selection is outside)
function getSelectionOffsets(el: HTMLElement) {
  const sel = window.getSelection()
  if (!sel?.rangeCount || !sel.focusNode || !el.contains(sel.focusNode)) return null
  const getOffset = (node: Node, offset: number) => {
    const range = document.createRange()
    range.selectNodeContents(el)
    range.setEnd(node, offset)
    return range.toString().length
  }
  const { startContainer, startOffset, endContainer, endOffset } = sel.getRangeAt(0)
  return {
    caret: getOffset(sel.focusNode, sel.focusOffset),
    start: getOffset(startContainer, startOffset),
    end: getOffset(endContainer, endOffset),
  }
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
