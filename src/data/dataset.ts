import * as tf from "@tensorflow/tfjs"
import { useGlobalStore, useSceneStore } from "@/store"
import { datasets } from "./datasets"
import { deleteAll, getAll, getData, putData, putDataBatches } from "./db"
import type {
  Dataset,
  DatasetDef,
  DatasetMeta,
  DbBatch,
  ParsedLike,
  PreprocessFunc,
  StoreMeta,
} from "./types"
import { preprocessFuncs } from "./preprocess"
import { useEffect, useMemo, useState } from "react"
import { useSearchParams } from "next/navigation"
import { tokenizers, type TokenizerType } from "./tokenizer"
import { clearBatchCache } from "./sample"

const DEFAULT_STORE_BATCH_SIZE = 100

export function useDataset(dsDef?: DatasetDef) {
  const isPreview = useSceneStore((s) => !s.isActive)
  const ds = useSceneStore((s) => s.ds)
  const setDs = useSceneStore((s) => s.setDs)
  const shouldLoadFullDs = useSceneStore((s) => s.shouldLoadFullDs)
  const setLoadFullDs = useSceneStore((s) => s.setLoadFullDs)
  useEffect(() => {
    async function loadDs() {
      if (!dsDef) return
      const nextDs = await getDsFromDef(dsDef, isPreview, shouldLoadFullDs)
      setDs(nextDs, true)
      if (shouldLoadFullDs && nextDs.loaded === "full") {
        setLoadFullDs(false)
      }
    }
    loadDs()
  }, [dsDef, isPreview, setDs, shouldLoadFullDs, setLoadFullDs])
  useSampleViewerIdxs()
  return ds
}

function useSampleViewerIdxs() {
  const ds = useSceneStore((s) => s.ds)
  const setSampleViewerIdxs = useSceneStore((s) => s.setSampleViewerIdxs)
  const subset = useSceneStore((s) => s.subset)
  useEffect(() => {
    if (!ds || !ds.sampleViewer) return
    const totalSamples = ds[subset].totalSamples
    const idxs = Array.from({ length: totalSamples }, (_, i) => i)
    setSampleViewerIdxs(idxs)
    return () => setSampleViewerIdxs([])
  }, [ds, subset, setSampleViewerIdxs])
}

export function useDsDef(dsKey?: string) {
  const isActive = useSceneStore((s) => s.isActive)
  const dsKeyFromParams = useSearchParams().get("ds")
  const dsDef = useMemo(() => datasets.find((d) => d.key === dsKey), [dsKey])
  const [dsMetaFromDb, setDsMeta] = useState<DatasetMeta | undefined>(undefined)
  useEffect(() => {
    if (!isActive || !dsKeyFromParams) return
    getDsMetaFromDb(dsKeyFromParams).then(setDsMeta)
    return () => setDsMeta(undefined)
  }, [isActive, dsKeyFromParams])
  return isActive ? (dsMetaFromDb ?? dsDef) : dsDef
}

export function getDsPath(dsDef: DatasetDef | DatasetMeta) {
  if (datasets.find((d) => d.key === dsDef.key)) {
    return `/play/${dsDef.key}`
  } else {
    const params = new URLSearchParams({ ds: dsDef.key })
    // mnist as fallback just to open one of the existing tiles
    return `/play/${dsDef.parentKey ?? "mnist"}?${params.toString()}`
  }
}

export async function getDsMetaFromDb(key: string) {
  const dsMeta = await getData<DatasetMeta>(key, "meta", "dsMeta")
  return dsMeta
}

function newStoreMeta(
  storeName: "train" | "test",
  totalSamples = 0,
  aspectRatio?: number,
): StoreMeta {
  return { index: storeName, totalSamples, aspectRatio }
}

export async function getDsFromDef(
  dsDef: DatasetDef | DatasetMeta,
  isPreview?: boolean,
  shouldLoadFullDs?: boolean,
) {
  const existingMeta = await getData<DatasetMeta>(dsDef.key, "meta", "dsMeta")
  const hasLatestData = existingMeta?.version.getTime() === dsDef.version.getTime()
  const needsFullLoad = shouldLoadFullDs && existingMeta?.loaded !== "full" && !isPreview
  const shouldLoad = !hasLatestData || !!needsFullLoad

  let newMeta: DatasetMeta | undefined
  if (shouldLoad) {
    newMeta = await loadAndSaveDsData(dsDef, isPreview)
  }

  const { key } = dsDef
  const train = (await getData<StoreMeta>(key, "meta", "train")) ?? newStoreMeta("train")
  const test = (await getData<StoreMeta>(key, "meta", "test")) ?? newStoreMeta("test")
  const storeBatchSize = dsDef.storeBatchSize || DEFAULT_STORE_BATCH_SIZE
  const preprocess = getPreprocessFunc(dsDef)
  const ds: Dataset = {
    ...dsDef,
    // a large one (not in the repo) is loaded with the model weights, see useModelCreate
    ...(!dsDef.model?.tokenizerUrl && (await loadTokenizer(dsDef))),
    train,
    test,
    preprocess,
    storeBatchSize,
    loaded: newMeta?.loaded ?? existingMeta?.loaded ?? "preview",
  }
  return ds
}

function getPreprocessFunc(dsDef: DatasetDef | DatasetMeta) {
  const funcName = dsDef.preprocessFunc
  if (!funcName) return
  const func = preprocessFuncs[funcName]
  return ((inp) => func(inp, dsDef.inputDims)) as PreprocessFunc
}

// the tokenizer of a dataset, nextToken: with its vocabulary as labels
export async function loadTokenizer(
  dsDef: DatasetDef | DatasetMeta,
  signal?: AbortSignal,
): Promise<Partial<Dataset>> {
  const tokenizerName = dsDef.tokenizerName
  if (!tokenizerName) return {}
  const Tokenizer = tokenizers[tokenizerName]
  const tokenizer = new Tokenizer() as TokenizerType
  if (tokenizer.init) await tokenizer.init(signal)
  return {
    tokenizer,
    ...(dsDef.task === "nextToken" && { outputLabels: getVocabulary(tokenizer) }),
  }
}

// nextToken: one output neuron per token
function getVocabulary(tokenizer: TokenizerType) {
  const vocabSize = Object.keys(tokenizer.decodeDict).length
  return Array.from({ length: vocabSize }, (_, i) => tokenizer.decode(i))
}

export async function loadAndSaveDsData(dsDef: DatasetDef, isPreview?: boolean) {
  const load = (isPreview && dsDef.loadPreview) || dsDef.loadFull
  if (load) {
    await tf.ready()
    const { xTrain, yTrain, xTest, yTest, xTrainRaw, xTestRaw, xTrainNames, xTestNames } =
      await load()
    await saveData(dsDef, "train", xTrain, yTrain, xTrainRaw, xTrainNames)
    if (xTest && yTest) await saveData(dsDef, "test", xTest, yTest, xTestRaw, xTestNames)
  }
  const dsMeta = dsDefToDsMeta(dsDef, isPreview)
  const newMeta = { index: "dsMeta", ...dsMeta }
  await putData(dsDef.key, "meta", newMeta)
  return newMeta
}

function dsDefToDsMeta(dsDef: DatasetDef, isPreview?: boolean): DatasetMeta {
  const { loadPreview, loadFull, ...dsMeta } = dsDef // eslint-disable-line @typescript-eslint/no-unused-vars
  const loaded = isPreview && !!loadPreview ? ("preview" as const) : ("full" as const)
  return { ...dsMeta, loaded }
}

async function saveData(
  dsDef: DatasetDef,
  storeName: "train" | "test",
  xs: ParsedLike,
  ys: ParsedLike,
  xsRaw?: ParsedLike,
  sampleNames?: string[],
  overwrite = true,
  aspectRatio?: number,
) {
  const { key: dbName, storeBatchSize = DEFAULT_STORE_BATCH_SIZE } = dsDef

  let oldSamplesX = 0
  let lastBatch: DbBatch | undefined // append: the samples of a partly filled last batch are written again
  if (overwrite) {
    await deleteAll(dbName, storeName)
  } else {
    const existingMeta = await getData<StoreMeta>(dbName, "meta", storeName)
    oldSamplesX = existingMeta?.totalSamples ?? 0
    if (oldSamplesX % storeBatchSize) {
      const lastIdx = Math.floor(oldSamplesX / storeBatchSize)
      lastBatch = await getData<DbBatch>(dbName, storeName, lastIdx)
    }
  }

  const [newSamplesX] = xs.shape
  const valsPerSample = dsDef.inputDims.reduce((a, b) => a * b)
  const valsPerSampleY = ys.shape.slice(1).reduce((a, b) => a * b, 1) // > 1 for sequences

  const numCarried = lastBatch ? oldSamplesX % storeBatchSize : 0
  const firstIdx = oldSamplesX - numCarried // multiple of storeBatchSize
  const xsData = prepend(lastBatch?.xs, xs.data)
  const ysData = prepend(lastBatch?.ys, ys.data)
  const xsRawData = xsRaw && prepend(lastBatch?.xsRaw, xsRaw.data)
  const names = sampleNames && [
    ...(lastBatch?.sampleNames ?? Array<string>(numCarried).fill("")),
    ...sampleNames,
  ]

  const batches: DbBatch[] = []
  for (let i = 0; i < numCarried + newSamplesX; i += storeBatchSize) {
    const index = Math.floor((i + firstIdx) / storeBatchSize)
    const sliceIdxs = [i * valsPerSample, (i + storeBatchSize) * valsPerSample]
    const batch = {
      index,
      xs: xsData.slice(...sliceIdxs),
      ys: ysData.slice(i * valsPerSampleY, (i + storeBatchSize) * valsPerSampleY),
      xsRaw: xsRawData?.slice(...sliceIdxs),
      sampleNames: names?.slice(i, i + storeBatchSize),
    }
    batches.push(batch)
  }

  await putDataBatches(dbName, storeName, batches)
  clearBatchCache(dbName)

  const totalSamples = oldSamplesX + newSamplesX
  aspectRatio = aspectRatio ?? dsDef.camProps?.aspectRatio
  const storeMeta = newStoreMeta(storeName, totalSamples, aspectRatio)
  await putData<StoreMeta>(dbName, "meta", storeMeta)
  return storeMeta
}

export interface TextSample {
  X: Int32Array // [seqLen], padded
  name: string // e.g. "notes.txt (2/7)", "" for typed texts
}

// nextToken: texts as training samples, encoded as in the input area. Longer texts are split into samples of
// seqLen tokens: only the first one starts with <START>, each next one with the last token of the previous one
// (its target is the next sample's 2nd token). Full samples are continued, without <END> in the training data,
// the last sample is always shorter (see sampleToTokens). Empty texts are skipped.
export function getTextSamples(ds: Dataset, texts: { text: string; name?: string }[]) {
  const { tokenizer } = ds
  if (!tokenizer || ds.task !== "nextToken")
    throw new Error("Text samples need a nextToken dataset")
  const [seqLen] = ds.inputDims
  const pad = tokenizer.encodeDict["<PAD>"]
  const stride = seqLen - 1
  return texts
    .filter(({ text }) => text.trim())
    .flatMap(({ text, name = "" }) => {
      const tokens = tokenizer.encode(text)
      const numSamples = Math.floor((tokens.length - 1) / stride) + 1
      return Array.from({ length: numSamples }, (_, i): TextSample => {
        const X = new Int32Array(seqLen).fill(pad)
        X.set(tokens.subarray(i * stride, i * stride + seqLen))
        return { X, name: name && numSamples > 1 ? `${name} (${i + 1}/${numSamples})` : name }
      })
    })
}

// appended to the train samples (targets: the tokens shifted by one)
export async function saveTextSamples(ds: Dataset, samples: TextSample[]) {
  const [seqLen] = ds.inputDims
  const xs = new Int32Array(samples.length * seqLen)
  const ys = new Int32Array(samples.length * seqLen).fill(ds.tokenizer!.encodeDict["<PAD>"])
  for (const [i, { X }] of samples.entries()) {
    xs.set(X, i * seqLen)
    ys.set(X.subarray(1), i * seqLen)
  }
  const shape = [samples.length, seqLen]
  // always with names: otherwise the names of the samples in a partly filled last batch would be lost
  const names = samples.map((s) => s.name)
  return saveData(ds, "train", { data: xs, shape }, { data: ys, shape }, undefined, names, false)
}

// nextToken: the text typed in the input area as training sample(s)
export async function addTextSample(ds: Dataset, text: string) {
  return saveTextSamples(ds, getTextSamples(ds, [{ text }]))
}

function prepend<T extends ParsedLike["data"]>(prev: ParsedLike["data"] | undefined, data: T): T {
  if (!prev?.length) return data
  const result = new (data.constructor as new (length: number) => T)(prev.length + data.length)
  result.set(prev)
  result.set(data, prev.length)
  return result
}

export async function addTrainData(
  dsDef: DatasetDef,
  xs: ParsedLike,
  ys: ParsedLike,
  xsRaw?: ParsedLike,
  aspectRatio?: number,
) {
  const newTrainMeta = await saveData(dsDef, "train", xs, ys, xsRaw, undefined, false, aspectRatio)
  return newTrainMeta
}

export async function resetData(dsKey: string, storeName: "train" | "test") {
  await deleteAll(dsKey, storeName)
  clearBatchCache(dsKey)
  const storeMeta = newStoreMeta(storeName, 0)
  await putData(dsKey, "meta", storeMeta)

  const scene = useGlobalStore.getState().scene
  const currDs = scene.getState().ds
  if (currDs && currDs.key === dsKey) {
    const newDs = { ...currDs, [storeName]: storeMeta }
    scene.setState({ ds: newDs, skipModelCreate: true })
  }
}

interface GetDbDataOpts {
  range?: IDBKeyRange
  returnRawX?: boolean
  noOneHot?: boolean
}

export async function getDbDataAsTensors(
  ds: Dataset,
  type: "train" | "test",
  opts: GetDbDataOpts = {},
) {
  const { range, returnRawX, noOneHot } = opts
  const batches = await getAll<DbBatch>(ds.key, type, range)
  if (!batches.length) return
  const isClassification = ds.task === "classification"
  await tf.ready()
  return tf.tidy(() => {
    const xBatchTensors = batches.map((b) => tf.tensor(b.xs))
    const shapeX = [-1, ...ds.inputDims] // -1 for unknown batch size
    const _X = tf.concat(xBatchTensors).reshape(shapeX)
    const X = ds.preprocess?.(_X) ?? _X
    const yBatches = batches.map((b) => tf.tensor(b.ys))
    const _yTensor = tf.concat(yBatches)
    // nextToken: sparse targets [samples, seqLen, 1] for sparseCategoricalCrossentropy
    const yTensor = ds.task === "nextToken" ? _yTensor.reshape([...shapeX, 1]).toFloat() : _yTensor
    const y = isClassification && !noOneHot ? tf.oneHot(yTensor, ds.outputLabels.length) : yTensor
    const XRaw =
      returnRawX && batches.find((b) => !!b.xsRaw)
        ? tf.concat(batches.map((b) => tf.tensor(b.xsRaw!))).reshape(shapeX)
        : undefined
    return { X, y, XRaw }
  })
}
