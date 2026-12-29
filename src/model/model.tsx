import { useEffect, useCallback, useContext, useTransition, useState, useRef } from "react"
import * as tf from "@tensorflow/tfjs"
import { SceneContext, useGlobalStore, setStatus, useSceneStore, clearStatus } from "@/store"
import { freeAllUnusedGpuBuffers } from "./free-gpu-buffers"
import { isModelSupported } from "./load-pretrained"
import { isModelCached, removeLegacyCache } from "./model-cache"
import { canUsePackedWeights } from "./packed/packed"
import { withPlaceholders } from "./packed/placeholder"
import { borrowModel, returnModel, returnSharedModel } from "./shared-model"
import { ExtLink } from "@/components/ui-elements/buttons"
import { useHasLesson } from "@/components/lesson"
import { getErrorMessage } from "@/utils/error"
import { useKeyCommand } from "@/utils/key-command"
import { loadTokenizer } from "@/data/dataset"
import { getLayerDef, layerDefMap } from "./layers"
import type { Dataset, DatasetDef } from "@/data"
import type { LayerConfigArray, LayerConfigMap } from "@/model/layers/types"
import type { ModelLoadState, ModelSlice } from "@/store/model"
import type { ModelDef } from "./models"

export function useModel(ds?: Dataset) {
  const model = useModelCreate(ds)
  useModelDispose(model, ds?.model?.unloadOnClose)
  useModelCompile(model, ds)
  useKeyCommand("m", showModelStatus)
  return model
}

const defaultConfigs: LayerConfigArray = [
  { className: "Dense", config: { units: 64, activation: "relu" } },
  { className: "Dense", config: { units: 10, activation: "relu" } },
]

function useModelCreate(ds?: Dataset) {
  // const isPreview = false // useSceneStore((s) => !s.isActive)
  const store = useContext(SceneContext)
  const model = useSceneStore((s) => s.model)
  const _setModel = useSceneStore((s) => s._setModel)
  const [setModel] = useModelTransition(_setModel)
  const backendReady = useGlobalStore((s) => s.backendReady)
  const shouldLoadWeights = useSceneStore((s) => s.shouldLoadWeights)
  const setLoadWeights = useSceneStore((s) => s.setLoadWeights)
  const configs = useSceneStore((s) => s.layerConfigs)
  const unloadOnClose = !!ds?.model?.unloadOnClose
  const isShared = !!ds?.model?.isShared
  const isClosed = useSceneStore((s) => !s.isActive) && unloadOnClose // other models: the same as if open
  const previewDsKey = useRef<string>(undefined) // the last created model is the preview of this dataset
  const lastLoading = useRef<AbortController>(undefined)
  useEffect(() => {
    async function loadModel() {
      if (!ds || !backendReady) return
      const scene = store ?? useGlobalStore.getState().scene
      if (scene.getState().skipModelCreate) {
        scene.setState({ skipModelCreate: false })
        if (!isClosed) return
      }
      // closed or opened again in the meantime. Other models continue: the effect also runs again for updated
      // metadata (skipModelCreate). Shared models: each run borrows the model, only one may give it to the scene
      if (unloadOnClose || isShared) lastLoading.current?.abort()
      if (isClosed && shouldLoadWeights) return setLoadWeights(false) // runs again

      if (ds.model && !configs) {
        if (!isModelSupported(ds.model)) return // see LoadWeightsButton
        const controller = new AbortController()
        lastLoading.current = controller
        const onCancel = () => {
          controller.abort()
          setLoadWeights(false)
        }
        const { signal } = controller
        // weights already downloaded: load the full model also for previews
        const isPreview =
          isClosed ||
          (ds.model.lazyLoadWeights && !shouldLoadWeights && !(await isModelCached(ds.model)))
        if (signal.aborted) return
        if (isPreview && previewDsKey.current === ds.key) return // still there, e.g. download cancelled
        const pt = await getPretrained(ds, isPreview, { signal, onCancel })
        if (signal.aborted) {
          if (pt.model) returnModel(pt.model)
          return
        }
        // failed (see the status): the preview stays, if there is one, with the button to try again
        if (!pt.model) return setLoadWeights(false)
        if (pt.tokenizer) scene.setState({ ds: { ...ds, ...pt.tokenizer }, skipModelCreate: true })
        previewDsKey.current = pt.loadState === "no-weights" ? ds.key : undefined
        if (pt.model === scene.getState().model) return returnModel(pt.model) // shared, already borrowed
        setModel(pt.model, pt.loadState, true)
      } else {
        previewDsKey.current = undefined
        setModel(createModel(ds, configs ?? defaultConfigs), "full", true)
      }
    }
    loadModel()
  }, [
    backendReady,
    ds,
    configs,
    setModel,
    setLoadWeights,
    shouldLoadWeights,
    store,
    unloadOnClose,
    isShared,
    isClosed,
  ])
  useEffect(() => {
    if (unloadOnClose || isShared) return () => lastLoading.current?.abort()
  }, [unloadOnClose, isShared])
  return model
}

type GetPretrainedModelResult = {
  model?: tf.LayersModel
  loadState: ModelLoadState
  tokenizer?: Partial<Dataset> // if it's loaded with the weights, see getDsFromDef
}

interface DownloadOptions {
  signal?: AbortSignal // cancels the download
  onCancel?: () => void // for the cancel button in the status
}

async function getPretrained(
  ds: Dataset,
  isPreview?: boolean,
  { signal, onCancel }: DownloadOptions = {},
): Promise<GetPretrainedModelResult> {
  const modelDef = ds.model!
  const { path, safetensors, tokenizerUrl } = modelDef
  removeLegacyCache()
  let statusId: string | undefined
  try {
    if (isPreview) {
      const model = safetensors
        ? await loadTopologyOnly(modelDef) // no weight files for tfjs
        : await tf.loadLayersModel(path, { streamWeights: true })
      return { model, loadState: "no-weights" }
    }
    const cancel = () => {
      clearStatus(id)
      onCancel?.()
    }
    const id = setStatus(<DownloadStatus onCancel={onCancel && cancel} />, 0)
    statusId = id
    const tokenizerPromise =
      tokenizerUrl && !ds.tokenizer ? loadTokenizer(ds, signal) : Promise.resolve(undefined)
    tokenizerPromise.catch(() => {}) // handled below, if the model doesn't fail first
    const model = await borrowModel(modelDef, {
      signal,
      onProgress: (loaded, total) =>
        setStatus(
          <DownloadStatus {...{ loaded, total }} onCancel={onCancel && cancel} />,
          loaded / total,
          { id },
        ),
      onInit: () => setStatus(`Initializing model ...`, -1, { id }),
    })
    try {
      const tokenizer = await tokenizerPromise
      clearStatus(id)
      return { model, loadState: "full", tokenizer }
    } catch (e) {
      returnModel(model)
      throw e
    }
  } catch (e) {
    if (statusId) clearStatus(statusId)
    if (!signal?.aborted) {
      console.warn("Failed to load pretrained model from", path, e)
      const message = getErrorMessage(e)
      setStatus(`Failed to load the model: ${message}`, null, { id: LOAD_ERROR_ID, duration: 15 })
    }
    return { model: undefined, loadState: null }
  }
}

const LOAD_ERROR_ID = "model_load_error"

const mb = (bytes: number, digits: number) => (bytes / 1e6).toFixed(digits)

interface DownloadStatusProps {
  loaded?: number // bytes
  total?: number
  onCancel?: () => void
}

// "Loading model weights", e.g. "12.8/222 MB (5 %)" and "cancel" in the rows below
function DownloadStatus({ loaded = 0, total, onCancel }: DownloadStatusProps) {
  return (
    <>
      <div>Loading model weights</div>
      {!!total && (
        <div>{`${mb(loaded, 1)}/${mb(total, 0)} MB (${Math.floor((loaded / total) * 100)} %)`}</div>
      )}
      {onCancel && (
        <button className="text-muted hover:text-accent active:text-accent" onClick={onCancel}>
          cancel
        </button>
      )}
    </>
  )
}

// model with random initial weights. 4-bit models: without values for the large ones (float32: LFM2.5 1.4 GB), they
// are only shown, see hasPlaceholders
async function loadTopologyOnly({ path, safetensors }: ModelDef) {
  const { modelTopology } = (await (await fetch(path)).json()) as { modelTopology: object }
  const withoutValues = safetensors?.is4Bit && canUsePackedWeights()
  return tf.loadLayersModel(
    tf.io.fromMemory({
      modelTopology: withoutValues ? withPlaceholders(modelTopology) : modelTopology,
    }),
  )
}

export function useModelTransition(
  _setModel: ModelSlice["_setModel"],
  onTransitionFinished?: () => void,
) {
  const hasLesson = useHasLesson()
  const [isPending, startTransition] = useTransition()
  const [statusId, setStatusId] = useState<string | null>(null)
  const modelToSet = useRef<tf.LayersModel | undefined>(undefined)
  const loadStateToSet = useRef<ModelLoadState | undefined>(undefined)

  const setModel = useCallback(
    async (model?: tf.LayersModel, loadState?: ModelLoadState, silent?: boolean) => {
      modelToSet.current = model
      loadStateToSet.current = loadState
      const id = setStatus(silent ? "" : "Creating model ...", -1)
      setStatusId(id)
    },
    [],
  )

  useEffect(() => {
    if (!statusId || !modelToSet.current) return
    startTransition(() => {
      _setModel(modelToSet.current, loadStateToSet.current)
    })
  }, [_setModel, statusId])

  useEffect(() => {
    if (!isPending || !statusId) return
    return () => {
      clearStatus(statusId)
      modelToSet.current = undefined
      loadStateToSet.current = undefined
      setStatusId(null)
      onTransitionFinished?.()
      if (!hasLesson) showModelStatus()
    }
  }, [isPending, statusId, onTransitionFinished, hasLesson])

  return [setModel, isPending] as const
}

const MODEL_STATUS_ID = "model_status"

// freeGpuMemory: tfjs would keep the buffers of the weights
function useModelDispose(model?: tf.LayersModel, freeGpuMemory?: boolean) {
  useEffect(() => {
    // dispose model on unmount
    if (!model) return
    return () => {
      try {
        clearStatus(MODEL_STATUS_ID)
        if (returnSharedModel(model)) return
        model.dispose()
        manuallyDisposeUnusedTensors(model)
        if (freeGpuMemory) freeAllUnusedGpuBuffers()
      } catch (e) {
        console.warn(e)
      }
    }
  }, [model, freeGpuMemory])
}

// The tile keeps its model for the preview (except with unloadOnClose), but not the buffers of previous computations (tfjs never frees them)
export function useFreeGpuMemory(isActive: boolean) {
  useEffect(() => {
    if (!isActive) return
    return () => {
      if (useGlobalStore.getState().backendReady) freeAllUnusedGpuBuffers()
    }
  }, [isActive])
}

function manuallyDisposeUnusedTensors(model: tf.LayersModel) {
  // kernel and bias tensors which are created during training and not disposed automatically
  const regVars = Object.values(tf.engine().state.registeredVariables)
  for (const tw of model.trainableWeights) {
    const size = [...(tw.shape as number[])].reduce((a, b) => a * b)
    const olds = regVars.filter(
      (v) =>
        v.size === size &&
        v.trainable === false &&
        !v.name.match(/(BatchNormalization|batch_normalization|moving_mean|moving_variance)/),
    )
    // console.log({ olds })
    olds.forEach((v) => tf.dispose(v))
  }
}

function showModelStatus() {
  const scene = useGlobalStore.getState().scene.getState()
  const { model, ds } = scene
  if (!model || !ds) return
  const totalSamples = ds.train?.totalSamples ?? 0
  const data = {
    Dataset: <ExtLink href={ds.aboutUrl}>{ds.name}</ExtLink>,
    Samples: totalSamples.toLocaleString("en-US"),
    Model: ds.model?.sourceUrl ? (
      <ExtLink href={ds.model.sourceUrl}>{ds.model.name ?? ds.model.key}</ExtLink>
    ) : (
      model.name
    ),
    Params: model.countParams().toLocaleString("en-US"),
  }
  setStatus({ data }, null, { id: MODEL_STATUS_ID })
}

function useModelCompile(model?: tf.LayersModel, ds?: Dataset) {
  const learningRate = useSceneStore((s) => s.trainConfig.learningRate)
  useEffect(() => {
    if (!model || !ds) return
    if (!isModelCompiled(model) || model.optimizer.getConfig().learningRate !== learningRate) {
      const isClassification = ds.task === "classification"
      const isNextToken = ds.task === "nextToken" // sparse targets, incl. <PAD> and <OOV> (no masking)
      model.compile({
        optimizer: tf.train.adam(learningRate),
        loss: isNextToken
          ? "sparseCategoricalCrossentropy"
          : isClassification
            ? "categoricalCrossentropy"
            : "meanSquaredError",
        metrics: isClassification || isNextToken ? ["accuracy"] : [],
      })
    }
  }, [model, ds, learningRate])
}

class LayerStack {
  nodes: tf.SymbolicTensor[]
  constructor(input: tf.SymbolicTensor) {
    this.nodes = [input]
  }
  add(layer: tf.layers.Layer, inputs: tf.SymbolicTensor[] = [this.last]) {
    const output = layer.apply(inputs) as tf.SymbolicTensor
    this.nodes.push(output)
  }
  get last() {
    return this.nodes[this.nodes.length - 1]
  }
  getNodeByLayerName(name: string) {
    return this.nodes.find((n) => n.sourceLayer.name === name)
  }
}

function createModel(ds: DatasetDef, layerConfigs: LayerConfigArray) {
  const input = tf.input({ shape: ds.inputDims, name: "nnv_Input" })
  const layerStack = new LayerStack(input)
  for (const [i, l] of layerConfigs.entries()) {
    const isOutput = i === layerConfigs.length - 1
    const config = { ...l.config, name: `nnv_${l.className}_${i}` }

    if (l.className === "InputLayer") {
      continue
    } else if (l.className === "Dense") {
      const newConfig = isOutput
        ? {
            ...config,
            units: ds.outputLabels.length,
            activation: ds.task === "regression" ? "linear" : "softmax",
            name: `nnv_Output`,
          }
        : config
      addDenseWithFlattenIfNeeded(layerStack, newConfig as LayerConfigMap["Dense"])
    } else if (l.className === "Add") {
      const lastNode = layerStack.last
      const makeLayer = getLayerDef(l.className)!.constructorFunc
      const { otherLayerNames, ...rest } = l.config as LayerConfigMap["Add"]
      const layer = makeLayer(rest)
      const otherNodes = otherLayerNames
        ? (otherLayerNames
            .map((name) => layerStack.getNodeByLayerName(name))
            .filter(Boolean) as tf.SymbolicTensor[])
        : [lastNode] // fallback for initialization
      layerStack.add(layer, [lastNode, ...otherNodes])
    } else if (l.className in layerDefMap) {
      const args = config as LayerConfigMap[typeof l.className]
      const makeLayer = getLayerDef(l.className)?.constructorFunc as (
        args: unknown,
      ) => tf.layers.Layer
      if (makeLayer) layerStack.add(makeLayer(args))
    } else {
      console.log("Unknown layer", l)
    }
  }

  const model = tf.model({
    inputs: input,
    outputs: layerStack.last,
  })

  return model
}

function addDenseWithFlattenIfNeeded(layerStack: LayerStack, denseArgs: LayerConfigMap["Dense"]) {
  const isMultiDim = layerStack.last.shape.length > 2
  if (isMultiDim) {
    layerStack.add(tf.layers.flatten())
  }
  layerStack.add(tf.layers.dense(denseArgs))
}

function isModelCompiled(model: tf.LayersModel) {
  return model.loss !== undefined && model.optimizer !== undefined
}
