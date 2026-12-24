export interface TextRange {
  start: number
  end: number // exclusive
}

interface HighlightedProps {
  text: string
  ranges?: TextRange[] // sorted, without overlaps
  offset?: number // of the text, if it is only a part of the one that the ranges refer to
}

// Only another color: the text of the prompt has to keep its width
export function Highlighted({ text, ranges = [], offset = 0 }: HighlightedProps) {
  const parts = []
  let pos = 0
  for (const range of ranges) {
    const start = Math.max(range.start - offset, pos)
    const end = Math.min(range.end - offset, text.length)
    if (start >= end) continue
    parts.push(
      text.slice(pos, start),
      <span key={start} className="text-marker">
        {text.slice(start, end)}
      </span>,
    )
    pos = end
  }
  return (
    <>
      {parts}
      {text.slice(pos)}
    </>
  )
}
