import type { DiffHunk, DiffLine } from "@/agent/diff"
import { Hint } from "./commands"

const LINE_STYLES: Record<DiffLine["type"], { sign: string; className: string }> = {
  context: { sign: " ", className: "" },
  add: { sign: "+", className: "bg-[#5fd67a]/20 text-white" },
  remove: { sign: "-", className: "bg-[#e0568c]/20 text-white" },
}

export const DiffView = ({ hunks }: { hunks: DiffHunk[] }) => {
  const maxNumber = Math.max(...hunks.flat().map((line) => line.number))
  const width = `${String(maxNumber).length}ch`
  return (
    <div className="pl-[2ch]">
      {hunks.map((hunk, i) => (
        <div key={i}>
          {i > 0 && <Hint>...</Hint>}
          {hunk.map(({ type, number, text }, j) => (
            <div key={j} className={`flex gap-[1ch] ${LINE_STYLES[type].className}`}>
              <span className="shrink-0 text-right text-muted select-none" style={{ width }}>
                {number}
              </span>
              <span className="shrink-0 whitespace-pre">{LINE_STYLES[type].sign}</span>
              <span className="min-w-0 whitespace-pre-wrap wrap-anywhere">{text}</span>
            </div>
          ))}
        </div>
      ))}
    </div>
  )
}
