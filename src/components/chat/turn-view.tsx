import { memo, useEffect, useState, type ReactNode } from "react"
import {
  getActivity,
  getTurnStats,
  splitPrompt,
  type Step,
  type ToolRun,
  type Turn,
} from "@/agent/turn"
import { useGlobalStore } from "@/store"
import { Highlighted, Spinner, useFrame } from "../tui"
import { Hint } from "./commands"
import { DiffView } from "./diff-view"
import { Markdown } from "./markdown"
import type { ChatResult, ToolCall } from "@/agent/types"

interface TurnViewProps {
  turn: Turn
  previous?: ChatResult // the last one before this turn
  showTrace: boolean // default for all turns
}

// a message of the user and the answer with its tool calls, expandable to all details
export const TurnView = memo(function TurnView({ turn, previous, showTrace }: TurnViewProps) {
  // own state until the default changes. Not in the store: expanding shouldn't scroll to the end
  const [toggled, setToggled] = useState({ showTrace, isOpen: showTrace })
  const isOpen = toggled.showTrace === showTrace ? toggled.isOpen : showTrace
  const { steps, error, isRunning } = turn
  const isAborted = steps.at(-1)?.result?.finishReason === "aborted"
  return (
    <div className="mt-[1lh]">
      <div>
        <span className="text-marker font-bold">{"> "}</span>
        <span className="text-white">
          <Highlighted text={turn.prompt} ranges={turn.mentions} />
        </span>
      </div>
      {steps.map((step, i) => (
        // the error of the last step is shown below, if the model didn't get another try
        <StepView key={i} step={step} showError={i < steps.length - 1 || !error} />
      ))}
      {isRunning && <Activity turn={turn} />}
      {isAborted && <Hint>interrupted</Hint>}
      {error && (
        <div>
          <span className="text-accent">✗</span> {error}
          {error.includes("context is full") && <Hint> /clear starts a new conversation</Hint>}
        </div>
      )}
      {steps.some((s) => s.result) && (
        <div>
          <button
            className="text-muted hover:text-foreground text-left cursor-pointer"
            aria-expanded={isOpen}
            onClick={() => setToggled({ showTrace, isOpen: !isOpen })}
          >
            {isOpen ? "▾" : "▸"} {formatStats(turn)}
          </button>
        </div>
      )}
      {isOpen &&
        steps.map((step, i) => (
          <StepTrace
            key={i}
            step={step}
            number={i + 1}
            previous={i > 0 ? steps[i - 1].result : previous}
          />
        ))}
    </div>
  )
})

const StepView = ({ step, showError }: { step: Step; showError: boolean }) => {
  const text = step.text.trim()
  const thinking = !step.result && step.thinking?.trim() // only in the trace afterwards
  return (
    <>
      {thinking && (
        <div>
          <Hint>{thinking}</Hint>
        </div>
      )}
      {text && <Markdown text={text} />}
      {step.toolRuns.map((run, i) => (
        <ToolRunView key={i} run={run} />
      ))}
      {showError && step.result?.error && (
        <div>
          <span className="text-accent">✗</span> <Hint>{step.result.error}</Hint>
        </div>
      )}
    </>
  )
}

const DIFF_ARGS = ["old_text", "new_text"] // already visible in the diff

const ToolRunView = ({ run }: { run: ToolRun }) => {
  const { call, diff } = run
  const hasDiff = !!diff?.length
  const args = Object.entries(call.args).filter(([key]) => !hasDiff || !DIFF_ARGS.includes(key))
  return (
    <div>
      <span className="text-marker">⚙</span>{" "}
      <Call call={{ name: call.name, args: Object.fromEntries(args) }} />
      <ToolResult run={run} />
      {hasDiff && <DiffView hunks={diff} />}
    </div>
  )
}

// arguments with several lines (code) as a block below
const Call = ({ call: { name, args } }: { call: ToolCall }) => {
  const entries = Object.entries(args)
  const blocks = entries.filter(([, value]) => isMultiline(value))
  const inline = entries.filter(([, value]) => !isMultiline(value))
  return (
    <>
      {formatCall({ name, args: Object.fromEntries(inline) })}
      {blocks.map(([key, value]) => (
        <div key={key} className="pl-[2ch] text-white">
          {String(value).replace(/^\n+|\s+$/g, "")}
        </div>
      ))}
    </>
  )
}

const isMultiline = (value: unknown) => typeof value === "string" && value.trim().includes("\n")

const ToolResult = ({ run: { result, isError } }: { run: ToolRun }) => (
  <>
    {" "}
    <Hint>→</Hint>{" "}
    {result === undefined ? (
      <Hint>...</Hint>
    ) : (
      <span className={isError ? "text-accent" : ""}>{result}</span>
    )}
  </>
)

function Activity({ turn }: { turn: Turn }) {
  const isWaiting = useGlobalStore((s) => !!s.chat.question) // of the model or for a permission
  const activity = isWaiting ? "Waiting for your answer" : getActivity(turn)
  return <Busy key={activity} activity={activity} />
}

function Busy({ activity }: { activity: string }) {
  const frame = useFrame(true)
  const seconds = useSeconds()
  return (
    <div>
      <Spinner frame={frame} />{" "}
      <Hint>
        {activity} ...{seconds > 0 && ` ${seconds}s`}
      </Hint>
    </div>
  )
}

// since the component was mounted
function useSeconds() {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const start = performance.now()
    const id = setInterval(() => setSeconds(Math.round((performance.now() - start) / 1000)), 1000)
    return () => clearInterval(id)
  }, [])
  return seconds
}

const plural = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`

function formatStats(turn: Turn) {
  const { numSteps, numToolCalls, outputTokens, tokensPerSec } = getTurnStats(turn)
  return [
    plural(numSteps, "step"),
    numToolCalls && plural(numToolCalls, "tool call"),
    plural(outputTokens, "token"),
    tokensPerSec && `${tokensPerSec.toFixed(0)} tokens/s`,
  ]
    .filter(Boolean)
    .join(" · ")
}

const formatCall = ({ name, args }: ToolCall) =>
  `${name}(${Object.entries(args)
    .map(([key, value]) => `${key}=${JSON.stringify(value)}`)
    .join(", ")})`

// Trace: what the model has really seen and written, as far as the backend knows it (raw)

interface StepTraceProps {
  step: Step
  number: number
  previous?: ChatResult
}

function StepTrace({ step: { result, toolRuns }, number, previous }: StepTraceProps) {
  if (!result) return null
  const { message, stats, raw, finishReason, error } = result
  const { promptTokens, cachedTokens, outputTokens, firstTokenMs, tokensPerSec } = stats
  return (
    <div className="my-[0.5lh] pl-[1ch] border-l border-menu-border">
      <div className="text-white">step {number}</div>
      <TraceSection
        title="prompt"
        info={[`${promptTokens} tokens`, !!cachedTokens && `${cachedTokens} cached`]}
      >
        {raw && <RawPrompt prompt={raw.prompt} previous={previous} />}
      </TraceSection>
      <TraceSection
        title="output"
        info={[
          plural(outputTokens, "token"),
          firstTokenMs !== undefined && `first after ${firstTokenMs.toFixed(0)} ms`,
          !!tokensPerSec && `${tokensPerSec.toFixed(1)} tokens/s`,
          finishReason !== "stop" && finishReason,
        ]}
      >
        {raw ? (
          <RawText text={raw.output} />
        ) : (
          <>
            {message.thinking && (
              <div>
                <Hint>{message.thinking}</Hint>
              </div>
            )}
            {message.content}
          </>
        )}
      </TraceSection>
      {error && <TraceSection title="error">{error}</TraceSection>}
      {toolRuns.map((run, i) => (
        <TraceSection
          key={i}
          title="tool"
          info={[run.call.name, run.ms !== undefined && `${run.ms.toFixed(0)} ms`]}
        >
          {JSON.stringify(run.call.args)}
          <ToolResult run={run} />
        </TraceSection>
      ))}
    </div>
  )
}

interface TraceSectionProps {
  title: string
  info?: (string | false)[]
  children?: ReactNode
}

const TraceSection = ({ title, info = [], children }: TraceSectionProps) => (
  <div>
    <span className="text-white">{title}</span> <Hint>{info.filter(Boolean).join(" · ")}</Hint>
    <div className="pl-[2ch]">{children}</div>
  </div>
)

// only what is new since the previous step, the rest on demand
function RawPrompt({ prompt, previous }: { prompt: string; previous?: ChatResult }) {
  const [showAll, setShowAll] = useState(false)
  const { known, added } = splitPrompt(prompt, previous)
  return (
    <>
      {known && (
        <button
          className="text-muted hover:text-foreground cursor-pointer"
          aria-expanded={showAll}
          onClick={() => setShowAll(!showAll)}
        >
          {showAll ? "▾ hide" : "▸ show"} the context before
        </button>
      )}
      {known && showAll && (
        <div>
          <RawText text={known} />
        </div>
      )}
      <div>
        <RawText text={added.replace(/^\n|\n$/g, "")} />
      </div>
    </>
  )
}

const SPECIAL_TOKEN = /(<\|[a-z_]+\|>|<\/?(?:think|tool_call)>)/

const RawText = ({ text }: { text: string }) =>
  text.split(SPECIAL_TOKEN).map((part, i) =>
    SPECIAL_TOKEN.test(part) ? (
      <span key={i} className="text-marker opacity-60">
        {part}
      </span>
    ) : (
      part
    ),
  )
