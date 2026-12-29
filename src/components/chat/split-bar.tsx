import { useEffect, useRef, type KeyboardEvent } from "react"
import { useDrag } from "@use-gesture/react"

const [MIN, MAX, DEFAULT] = [25, 75, 100 / 3] // width of the chat in % of the window, default as in globals.css
const KEY_STEP = 2

/** Between chat and scene. Sets only the CSS variable --split: the layout changes without rendering React */
export function SplitBar() {
  const ref = useRef<HTMLDivElement>(null)
  const percent = useRef(DEFAULT)

  const setPercent = (value: number) => {
    percent.current = Math.min(Math.max(value, MIN), MAX)
    document.documentElement.style.setProperty("--split", `${percent.current}%`)
    ref.current?.setAttribute("aria-valuenow", `${Math.round(percent.current)}`)
  }
  useEffect(() => () => void document.documentElement.style.removeProperty("--split"), [])

  const bind = useDrag(
    ({ movement: [x], memo: start = percent.current }: { movement: number[]; memo?: number }) => {
      setPercent(start + (x / window.innerWidth) * 100)
      return start
    },
    { pointer: { keys: false }, filterTaps: true },
  )

  const onKeyDown = (e: KeyboardEvent) => {
    const steps: Record<string, number> = { ArrowLeft: -KEY_STEP, ArrowRight: KEY_STEP }
    if (!(e.key in steps)) return
    e.preventDefault()
    e.stopPropagation() // e.g. the next sample
    setPercent(percent.current + steps[e.key])
  }

  return (
    <div
      ref={ref}
      {...bind()}
      role="separator"
      aria-label="Resize chat and scene"
      aria-orientation="vertical"
      aria-valuemin={MIN}
      aria-valuemax={MAX}
      aria-valuenow={Math.round(DEFAULT)}
      tabIndex={0}
      className="group/split fixed inset-y-0 left-(--split) z-41 w-3 -translate-x-1/2 flex justify-center cursor-col-resize touch-none select-none outline-none"
      onKeyDown={onKeyDown}
      onDoubleClick={() => setPercent(DEFAULT)}
      onMouseDown={(e) => e.preventDefault()} // no text selection, the prompt keeps the focus
    >
      <div className="h-full w-0.5 group-hover/split:bg-accent group-active/split:bg-accent group-focus-visible/split:bg-accent" />
    </div>
  )
}
