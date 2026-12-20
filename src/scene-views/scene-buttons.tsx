import { useGlobalStore, useHasFocussed, useSceneStore } from "@/store"
import { Button, Select } from "@/components/ui-elements"
import { isModelSupported } from "@/model/load-pretrained"
import type { Dataset } from "@/data"
import type { View } from "@/store/view"

export const SceneButtons = () => {
  const view = useSceneStore((s) => s.view)
  return (
    <div
      className={`max-w-75 flex gap-2 flex-wrap justify-start w-auto pointer-events-auto screenshot:hidden`}
    >
      <LoadFullDsButton />
      <ViewSelect />
      {view === "evaluation" && <ViewSubsetSelect />}
      {view === "layers" && <ToggleHiddenLayersButton />}
      <ShowAllLayersBtn />
    </div>
  )
}

function ToggleHiddenLayersButton() {
  const showHidden = useSceneStore((s) => s.vis.showHiddenLayers)
  const toggleHidden = useSceneStore((s) => s.vis.toggleShowHiddenLayers)
  return (
    <Button variant="secondary" onClick={toggleHidden}>
      {showHidden ? "hide" : "show"} hidden
    </Button>
  )
}

export function LoadWeightsButton() {
  const ds = useSceneStore((s) => s.ds)
  const shouldLoadWeights = useSceneStore((s) => s.shouldLoadWeights)
  const loadState = useSceneStore((s) => s.modelLoadState)
  const setLoadWeights = useSceneStore((s) => s.setLoadWeights)
  const backendReady = useGlobalStore((s) => s.backendReady)
  if (!ds || !ds.model) return null
  if (backendReady && !isModelSupported(ds.model)) {
    return (
      <span className="text-accent">
        {ds.model.name ?? ds.name} needs WebGPU, which is not available in this browser
      </span>
    )
  }
  const isPreview = ds.model.lazyLoadWeights && loadState === "no-weights"
  if (!isPreview || shouldLoadWeights) return null
  return (
    <div className="flex gap-2 screenshot:hidden">
      <span className="text-accent">PREVIEW</span>
      <Button
        onClick={(e) => {
          e.stopPropagation()
          setLoadWeights(true)
        }}
        className="pointer-events-auto"
      >
        load model weights
      </Button>
    </div>
  )
}

function LoadFullDsButton() {
  const dsLoaded = useSceneStore((s) => !!s.ds)
  const isDsPreview = useSceneStore((s) => s.ds?.loaded !== "full")
  const shouldLoadFullDs = useSceneStore((s) => s.shouldLoadFullDs)
  const setLoadFull = useSceneStore((s) => s.setLoadFullDs)
  if (!isDsPreview || shouldLoadFullDs || !dsLoaded) return null
  return (
    <>
      <span className="text-accent">PREVIEW</span>
      <Button onClick={() => setLoadFull(true)} className="pointer-events-auto">
        load full data
      </Button>
    </>
  )
}

type ViewOption = {
  value: View
  label?: string
  cond?: (ds?: Dataset) => boolean
}

const VIEWS: ViewOption[] = [
  { value: "layers", label: "layers view" },
  { value: "graph", label: "graph view" },
  { value: "map", cond: (ds?: Dataset) => !!ds?.mapProps },
  { value: "evaluation", label: "evaluation" },
]

function ViewSelect() {
  const view = useSceneStore((s) => s.view)
  const setView = useSceneStore((s) => s.setView)
  const ds = useSceneStore((s) => s.ds)
  const views = VIEWS.filter((v) => !v.cond || v.cond(ds))
  if (views.length < 2) return null
  return (
    <Select options={views} value={view} onChange={(val) => setView(val as View)} label="view" />
  )
}

function ViewSubsetSelect() {
  const ds = useSceneStore((s) => s.ds)
  const view = useSceneStore((s) => s.view)
  const subset = useSceneStore((s) => s.subset)
  const setSubset = useSceneStore((s) => s.setSubset)
  if (!ds || view === "graph") return null
  const subsets = (["train", "test"] as const).filter((s) => ds[s].totalSamples > 0)
  if (subsets.length < 2) return null
  return (
    <Select
      options={subsets.map((s) => ({ value: s, label: `${s} data` }))}
      value={subset}
      onChange={(val) => setSubset(val as (typeof subsets)[number])}
      className="pointer-events-auto"
      label="subset"
    />
  )
}

function ShowAllLayersBtn() {
  const view = useSceneStore((s) => s.view)
  const hasFocussed = useHasFocussed()
  const setFocussedIdx = useSceneStore((s) => s.setFocussedLayerIdx)
  if (view !== "layers" || !hasFocussed) return null
  return (
    <Button
      onClick={() => setFocussedIdx(undefined)}
      variant="transparent"
      className="border-menu-border!"
    >
      &lt; back
    </Button>
  )
}
