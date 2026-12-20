import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react"
import throttle from "lodash.throttle"
import { clearStatus, setStatus, useSceneStore } from "@/store"
import { Button } from "@/components/ui-elements"
import { getSeqPosition, sampleNextToken } from "./next-token"
import { InputArea } from "./input-area"
import { addTextSample } from "./dataset"
import { isLoraDs } from "@/model/lora/training"
import { matchesKeys } from "@/utils/key-command"
import type { Dataset, SampleRaw } from "./types"

export const TextArea = ({ title = "" }) => {
  const [text, setText] = useState("")
  const ds = useSceneStore((s) => s.ds)
  const sample = useSceneStore((s) => s.sample)
  const sampleIdx = useSceneStore((s) => s.sampleIdx)
  const setCustomSample = useSceneStore((s) => s.setCustomSample)
  const [isAutocompleting, setIsAutocompleting] = useState(false)

  const updateSample = useMemo(
    () =>
      throttle((newText: string) => {
        const newSample = ds && textToSample(newText, ds)
        if (newSample) setCustomSample(newSample)
      }, INPUT_THROTTLE),
    [ds, setCustomSample],
  )
  useEffect(() => () => updateSample.cancel(), [updateSample])

  // text that was typed before the tokenizer was there (if it's loaded with the model weights)
  const hasTokenizer = !!ds?.tokenizer
  const hadTokenizer = useRef(hasTokenizer)
  useEffect(() => {
    if (!hasTokenizer || hadTokenizer.current) return
    hadTokenizer.current = true
    if (text) updateSample(text)
  }, [hasTokenizer, text, updateSample])

  // show text of the selected dataset sample (editable); custom samples have no sampleIdx
  const dsSample =
    sample && sampleIdx !== undefined && sample.index === sampleIdx ? sample : undefined
  const [shownSample, setShownSample] = useState<typeof dsSample>(undefined)
  if (dsSample && dsSample !== shownSample && ds?.tokenizer) {
    setShownSample(dsSample)
    setText(ds.tokenizer.decodeText(dsSample.rawX ?? dsSample.X))
    setIsAutocompleting(false)
  }
  useEffect(() => {
    if (dsSample) updateSample.cancel() // drop pending input from the previous sample
  }, [dsSample, updateSample])

  const handleChange = (newText: string) => {
    setText(newText)
    updateSample(newText)
  }

  const probs = useNextWordProbs()
  const suggestions = useNextWordSuggestions(probs)
  const appendToken = (token: number) => {
    if (ds?.tokenizer) handleChange(ds.tokenizer.append(text, token))
  }
  useAutocomplete(isAutocompleting, setIsAutocompleting, text, probs, appendToken, handleChange)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  useEffect(() => {
    // autocomplete: keep the newest words in view (runs after each appended word)
    const textarea = textareaRef.current
    if (isAutocompleting && text && textarea) textarea.scrollTop = textarea.scrollHeight
  }, [isAutocompleting, text])
  const handleInput = (newText: string) => {
    setIsAutocompleting(false) // typing stops autocomplete
    handleChange(newText)
  }
  // after saving a training sample: ready for the next one
  const clearAndFocus = () => {
    handleInput("")
    textareaRef.current?.focus()
  }

  const canSaveForTraining = isLoraDs(ds)
  const saveForTraining = useSaveForTraining(text, clearAndFocus)

  const canAutocomplete = ds?.task === "nextToken" && !!probs
  const toggleAutocomplete = () => setIsAutocompleting((v) => !v)
  // Enter: autocomplete (Shift+Enter: new line), Esc: clear, cmd+s: save
  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.nativeEvent.isComposing) return // e.g. confirming an IME candidate
    if (matchesKeys(e, KEYS.autocomplete) && canAutocomplete) {
      e.preventDefault()
      toggleAutocomplete()
    } else if (matchesKeys(e, KEYS.clear)) {
      e.preventDefault()
      handleInput("")
    } else if (matchesKeys(e, KEYS.save) && canSaveForTraining) {
      e.preventDefault() // also if nothing to save: no browser save dialog
      if (!saveForTraining.disabled) saveForTraining.save()
    }
  }

  return (
    <InputArea
      title={title}
      buttons={
        <>
          <Button onClick={() => handleInput("")} variant="secondary">
            clear
          </Button>
          {canSaveForTraining && (
            <Button
              onClick={saveForTraining.save}
              variant="secondary"
              disabled={saveForTraining.disabled}
              title="Save as training data"
              keyHint={KEYS.save}
            >
              save
            </Button>
          )}
          {ds?.task === "nextToken" && (
            <Button
              onClick={toggleAutocomplete}
              disabled={!canAutocomplete}
              keyHint={KEYS.autocomplete}
            >
              {isAutocompleting ? "stop" : "complete"}
            </Button>
          )}
        </>
      }
    >
      <div className="w-full aspect-square flex flex-col border-2 rounded-2xl bg-box-dark border-menu-border focus-within:border-accent">
        <textarea
          ref={textareaRef}
          className="flex-1 min-h-0 p-3 bg-transparent resize-none outline-none"
          value={text}
          onChange={(e) => handleInput(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        {!!suggestions.length && (
          // sm: max. 2 rows of chips (2 * h-6.5 + gap-1 + p-2), a 3rd row is cut off: no layout shifts
          <div className="flex overflow-auto sm:flex-wrap sm:h-18 sm:overflow-hidden gap-1 p-2">
            {suggestions.map(({ token, word, prob }) => (
              <Button key={token} variant="chip" onClick={() => appendToken(token)}>
                {word}&nbsp;<span className="opacity-50">{Math.round(prob * 100)}%</span>
              </Button>
            ))}
          </div>
        )}
      </div>
    </InputArea>
  )
}

// LoRA: saves the text as training sample (see model/lora)
function useSaveForTraining(text: string, onSaved: () => void) {
  const ds = useSceneStore((s) => s.ds)
  const updateMeta = useSceneStore((s) => s.updateMeta)
  const isTraining = useSceneStore((s) => s.isTraining)
  const [isSaving, setIsSaving] = useState(false)
  const save = async () => {
    if (!ds) return
    setIsSaving(true)
    try {
      const meta = await addTextSample(ds, text)
      updateMeta("train", meta)
      setStatus(`Saved as training sample ${meta.totalSamples}`, null, { id: SAVE_STATUS_ID })
      onSaved()
    } finally {
      setIsSaving(false)
    }
  }
  return { save, disabled: !text.trim() || isTraining || isSaving }
}

const SAVE_STATUS_ID = "save_training_sample"

// while typing in the textarea (see handleKeyDown), shown as hints on the buttons (except clear: space)
const KEYS = { autocomplete: "Enter", clear: "Escape", save: "mod+s" }

const INPUT_THROTTLE = 0 // ms, min. time between sample updates (typing, suggestions, autocomplete)
const NUM_SUGGESTIONS = 5
const AUTOCOMPLETE_TEMPERATURE = 0.8 // < 1: more likely words, as generate() in ml-notebooks/tweets.py
const AUTOCOMPLETE_TOP_P = 0.9 // only the most likely words that cover 90% of the probability
const AUTOCOMPLETE_DELAY = 0 // ms between words, 0: as fast as inference allows (min. INPUT_THROTTLE)
const AUTOCOMPLETE_STATUS_ID = "autocomplete"

// nextToken: probabilities for the next word (output layer activations at the current position)
function useNextWordProbs() {
  const ds = useSceneStore((s) => s.ds)
  const outputLayerIdx = useSceneStore((s) => s.allLayers.at(-1)?.index)
  const probs = useSceneStore((s) =>
    outputLayerIdx === undefined ? undefined : s.activations[outputLayerIdx]?.activations,
  )
  return ds?.task === "nextToken" ? probs : undefined
}

// nextToken: most probable next words
function useNextWordSuggestions(probs?: Float32Array) {
  const ds = useSceneStore((s) => s.ds)
  return useMemo(() => {
    const tokenizer = ds?.tokenizer
    if (ds?.task !== "nextToken" || !tokenizer || !probs) return []
    const specialTokens = new Set(
      ["<PAD>", "<START>", "<OOV>", "<END>"].map((t) => tokenizer.encodeDict[t]),
    )
    return getTopTokens(probs, NUM_SUGGESTIONS, specialTokens).map(({ prob, token }) => ({
      token,
      word: tokenizer.decode(token).replaceAll("\n", "↵"),
      prob,
    }))
  }, [ds, probs])
}

// nextToken: appends sampled words until <END> or the max. length is reached. Each new word changes the
// sample, the model computes the activations (visualized) and the probabilities for the next word.
// Chat models: the tokenizer adapts the text before and after (e.g. starts the answer, see Lfm2ChatTokenizer)
function useAutocomplete(
  isAutocompleting: boolean,
  setIsAutocompleting: (value: boolean) => void,
  text: string,
  probs: Float32Array | undefined,
  appendToken: (token: number) => void,
  setText: (text: string) => void,
) {
  const ds = useSceneStore((s) => s.ds)
  // not as effect deps: re-renders would restart the delay
  const dsTokenizer = ds?.tokenizer
  const latest = useRef({ text, probs, appendToken, setText, tokenizer: dsTokenizer })
  useEffect(() => {
    latest.current = { text, probs, appendToken, setText, tokenizer: dsTokenizer }
  })
  const usedProbs = useRef<Float32Array>(undefined) // each prediction is used only once
  const stats = useRef({ numTokens: 0, firstTokenTime: 0, lastTokenTime: 0, contextUsed: 0 })
  useEffect(() => {
    if (!isAutocompleting) return
    const current = latest.current
    const startText = current.tokenizer?.startCompletion?.(current.text) ?? current.text
    const isChanged = startText !== current.text
    if (isChanged) current.setText(startText)
    // (re)start with the current prediction, for a changed text: with the next one
    usedProbs.current = isChanged ? current.probs : undefined
    stats.current = { numTokens: 0, firstTokenTime: 0, lastTokenTime: 0, contextUsed: 0 }
    return () => {
      // stopped (or unmounted): keep the final stats, expiring
      const { numTokens } = stats.current
      if (!numTokens) return clearStatus(AUTOCOMPLETE_STATUS_ID)
      const data = getAutocompleteStats(stats.current)
      setStatus({ title: "Autocomplete finished", data }, null, { id: AUTOCOMPLETE_STATUS_ID })
    }
  }, [isAutocompleting])
  useEffect(() => {
    const tokenizer = ds?.tokenizer
    if (!isAutocompleting || !tokenizer || !probs || probs === usedProbs.current) return
    const step = () => {
      usedProbs.current = probs
      const { "<PAD>": pad, "<START>": start, "<OOV>": oov, "<END>": end } = tokenizer.encodeDict
      const token = sampleNextToken(probs, {
        temperature: ds.temperature ?? AUTOCOMPLETE_TEMPERATURE,
        topP: AUTOCOMPLETE_TOP_P,
        // <END> can be the same token as <PAD> and <START> (TinyStories: <|endoftext|>)
        excludedTokens: [pad, start, oov, ...(tokenizer.excludedTokens ?? [])].filter(
          (t) => t !== undefined && t !== end,
        ),
      })
      const seqLen = ds.inputDims[0]
      const seqPos = getSeqPosition(tokenizer.encode(latest.current.text, seqLen), tokenizer)
      if (token === end || seqPos >= seqLen - 1) {
        setIsAutocompleting(false)
        const current = latest.current
        if (token === end && tokenizer.endCompletion)
          current.setText(tokenizer.endCompletion(current.text))
      } else {
        latest.current.appendToken(token)
        const { current } = stats
        current.numTokens++
        current.lastTokenTime = performance.now()
        if (current.numTokens === 1) current.firstTokenTime = current.lastTokenTime
        current.contextUsed = Math.min((seqPos + 1) / (seqLen - 1), 1)
        const data = getAutocompleteStats(current)
        setStatus({ title: "Autocomplete ...", data }, null, { id: AUTOCOMPLETE_STATUS_ID })
      }
    }
    // no delay: right away, a timeout would wait for the next frame to render (~15ms per word)
    if (AUTOCOMPLETE_DELAY <= 0) return step()
    const timeout = setTimeout(step, AUTOCOMPLETE_DELAY)
    return () => clearTimeout(timeout)
  }, [isAutocompleting, setIsAutocompleting, probs, ds])
}

// the n most probable tokens, sorted (single pass instead of sorting the whole vocabulary)
function getTopTokens(probs: Float32Array, n: number, excluded: Set<number>) {
  const top: { prob: number; token: number }[] = []
  for (let token = 0; token < probs.length; token++) {
    const prob = probs[token]
    if ((top.length === n && prob <= top[n - 1].prob) || excluded.has(token)) continue
    const idx = top.findIndex((t) => prob > t.prob)
    top.splice(idx === -1 ? top.length : idx, 0, { prob, token })
    if (top.length > n) top.pop()
  }
  return top
}

// tokens/s: average from the first to the last token (the 1st one uses the prediction that was already there)
function getAutocompleteStats(stats: {
  numTokens: number
  firstTokenTime: number
  lastTokenTime: number
  contextUsed: number
}) {
  const { numTokens, firstTokenTime, lastTokenTime } = stats
  const seconds = (lastTokenTime - firstTokenTime) / 1000
  const tokensPerSec = numTokens > 1 && seconds > 0 ? (numTokens - 1) / seconds : undefined
  return {
    // Tokens: `${numTokens}`,
    // Context: `${Math.round(contextUsed * 100)} %`,
    "": tokensPerSec ? `${tokensPerSec.toFixed(1)} tokens/s` : "",
  }
}

function textToSample(text: string, ds: Dataset): SampleRaw | undefined {
  if (!ds.tokenizer) return
  const X = ds.tokenizer.encode(text, ds.inputDims[0])
  return { X, index: Date.now() }
}
