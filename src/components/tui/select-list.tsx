import { useEffect, useRef } from "react"
import type { ReactNode } from "react"

export interface SelectOption {
  value: string
  label?: string // default: the value
  marker?: ReactNode // before the label
  isCurrent?: boolean // the value in use
  description?: ReactNode
}

interface SelectListProps {
  id: string
  ariaLabel: string
  options: SelectOption[]
  selectedIdx: number // -1: none
  isWrapping?: boolean // shows long options completely, in several lines
  onSelect: (option: SelectOption) => void
  onPick: (option: SelectOption) => void
}

export const getOptionId = (listId: string, idx: number) => `${listId}-${idx}`

const getLabel = ({ label, value }: SelectOption) => label ?? value

// one line per option, unless isWrapping. The keys are handled by the prompt, which keeps the focus
export function SelectList(props: SelectListProps) {
  const { id, ariaLabel, options, selectedIdx, isWrapping, onSelect, onPick } = props
  const selectedRef = useRef<HTMLDivElement>(null)
  const selectedValue = options[selectedIdx]?.value
  useEffect(() => {
    selectedRef.current?.scrollIntoView({ block: "nearest" })
    // oxlint-disable-next-line react/exhaustive-effect-dependencies -- follow the selection
  }, [selectedValue])
  if (!options.length) return <div className="text-muted">no matches</div>
  const width = Math.max(...options.map((o) => getLabel(o).length)) + 2
  const layout = isWrapping
    ? "whitespace-pre-wrap wrap-break-word pl-[2ch] -indent-[2ch]"
    : "whitespace-pre overflow-hidden text-ellipsis"
  const hasCurrent = options.some((o) => o.isCurrent)
  return (
    <div id={id} role="listbox" aria-label={ariaLabel} className="max-h-[40cqh] overflow-y-auto">
      {options.map((option, i) => {
        const isSelected = i === selectedIdx
        return (
          <div
            key={option.value}
            ref={isSelected ? selectedRef : undefined}
            id={getOptionId(id, i)}
            role="option"
            aria-selected={isSelected}
            className={`${layout} cursor-pointer ${isSelected ? "bg-secondary/50" : ""}`}
            onMouseDown={(e) => e.preventDefault()} // keeps the focus
            onMouseMove={() => !isSelected && onSelect(option)} // not onMouseEnter: also fires when scrolling
            onClick={(e) => {
              const isLink = (e.target as Element).closest("a, button") // in the description
              if (!isLink) onPick(option)
            }}
          >
            <span className="text-marker">{isSelected ? "❯ " : "  "}</span>
            {hasCurrent && <span className="text-marker">{option.isCurrent ? "* " : "  "}</span>}
            {option.marker && <>{option.marker} </>}
            <span className="text-white">
              {isWrapping ? getLabel(option) : getLabel(option).padEnd(width)}
            </span>
            {option.description}
          </div>
        )
      })}
    </div>
  )
}
