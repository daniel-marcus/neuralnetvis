import { useCallback, useEffect, useMemo, useState } from "react"
import * as tf from "@tensorflow/tfjs"
import { CollapsibleWithTitle, Button, InputRowsWrapper, TextInput } from "@/components/ui-elements"
import { clearStatus, setStatus, useCurrScene } from "@/store"
import type { SubmitEvent } from "react"
import { useModelTransition } from "@/model/model"
import { importKerasModel } from "@/model/import-keras"
import { hasPackedWeights } from "@/model/packed/packed"
import { hasPlaceholders } from "@/model/packed/placeholder"

export function MyModels() {
  const model = useCurrScene((s) => s.model)
  const [updTrigger, setUpdTrigger] = useState(0)
  const updateList = useCallback(() => setUpdTrigger((t) => t + 1), [])
  const [showImportForm, setShowImportForm] = useState(false)
  const defaultName = useCurrScene((s) => `my_${s.ds?.key ?? ""}_model`)
  const [modelName, setModelName] = useState<string>(defaultName)
  // 4-bit models (also their preview without weights): not supported
  const is4Bit = useMemo(
    () => !!model && (hasPackedWeights(model) || hasPlaceholders(model)),
    [model],
  )
  const saveModel = async () => {
    // TODO: also save dataset key?
    if (!model || is4Bit) return
    model.name = modelName // eslint-disable-line react-hooks/immutability
    await model.save(`indexeddb://${modelName}`)
    setStatus("Model saved to IndexedDB")
    updateList()
  }
  const onUploadFinished = useCallback(() => {
    updateList()
    setShowImportForm(false)
  }, [updateList])
  return (
    <CollapsibleWithTitle title="my models" border={false} collapsed>
      <InputRowsWrapper>
        <SavedModels updTrigger={updTrigger} />
        <div className="flex justify-between gap-2">
          <TextInput onChange={setModelName} value={modelName} />
          <div className="flex gap-2">
            <Button
              onClick={saveModel}
              disabled={!model || is4Bit}
              title={is4Bit ? "Models with 4-bit weights can't be saved" : undefined}
            >
              save
            </Button>
            <Button variant="secondary" onClick={() => setShowImportForm((i) => !i)}>
              import
            </Button>
          </div>
        </div>
        {showImportForm && <ImportForm onUploadFinished={onUploadFinished} />}
      </InputRowsWrapper>
    </CollapsibleWithTitle>
  )
}

const exportModel = async (modelKey: string) => {
  const model = await tf.loadLayersModel(`indexeddb://${modelKey}`)
  await model.save(`downloads://${modelKey}`)
}

function SavedModels({ updTrigger }: { updTrigger: number }) {
  const [savedModels, setSavedModels] = useState<string[]>([])
  const updateModelList = () => getModelNamesFromDb().then(setSavedModels)
  useEffect(() => {
    updateModelList()
  }, [updTrigger])

  const _setModel = useCurrScene((s) => s._setModel)
  const [setModel] = useModelTransition(_setModel)

  const loadModel = async (modelName: string) => {
    const newModel = await tf.loadLayersModel(`indexeddb://${modelName}`)
    setModel(newModel)
  }
  const removeModel = async (modelName: string) => {
    await tf.io.removeModel(`indexeddb://${modelName}`)
    updateModelList()
  }
  if (!savedModels.length) return null
  return (
    <ul>
      {savedModels.map((m, i) => (
        <li key={i} className="flex justify-between has-menu-border">
          <button
            className="flex-1 min-w-0 text-left truncate active:text-white"
            onClick={() => loadModel(m)}
          >
            {m}
          </button>
          <div className="flex gap-2 flex-nowrap">
            <button className="px-2 active:text-white" onClick={() => exportModel(m)}>
              export
            </button>
            <button className="active:text-white" onClick={() => removeModel(m)}>
              x
            </button>
          </div>
        </li>
      ))}
    </ul>
  )
}

async function getModelNamesFromDb(): Promise<string[]> {
  const allModels = await tf.io.listModels()
  const modelNames = Object.keys(allModels).map((k) => k.replace(/^indexeddb:\/\//, ""))
  return modelNames
}

interface ImportFormProps {
  onUploadFinished: () => void
}

const IMPORT_STATUS = "import_status"

function ImportForm({ onUploadFinished }: ImportFormProps) {
  const _setModel = useCurrScene((s) => s._setModel)
  const onImportFinished = useCallback(() => {
    clearStatus(IMPORT_STATUS)
    onUploadFinished()
  }, [onUploadFinished])
  const [setModel] = useModelTransition(_setModel, onImportFinished)
  const [modelFiles, setModelFiles] = useState<FileList | null>(null)
  const importModel = useCallback(
    async (e?: SubmitEvent<HTMLFormElement>) => {
      e?.preventDefault()
      if (!modelFiles) return

      let newModel: tf.LayersModel | undefined

      if (modelFiles[0].name.toLowerCase().endsWith(".keras")) {
        newModel = await importKerasModel(modelFiles[0])
      } else {
        // assume model.json + weights.bin files
        setStatus("Importing model ...", -1, { id: IMPORT_STATUS })
        newModel = await tf.loadLayersModel(tf.io.browserFiles([...modelFiles]))
        // const fileContent = await modelFiles[0].text()
        // const json = JSON.parse(fileContent)
        // newModel = await tf.models.modelFromJSON(json)
      }

      if (newModel) {
        await newModel.save(`indexeddb://imported_${newModel.name}`)
        setModel(newModel)
      }
    },
    [modelFiles, setModel],
  )
  useEffect(() => {
    if (!modelFiles) return
    importModel()
  }, [modelFiles, importModel])
  return (
    <form onSubmit={importModel}>
      <div className="pl-4 border-l border-menu-border flex flex-col gap-2">
        <label className="block cursor-pointer input-appearance">
          {modelFiles ? modelFiles.length + " model file(s) selected" : "Choose model file(s)"}
          <input
            type="file"
            multiple
            id="model-files"
            className="hidden text-transparent"
            placeholder="Choose files"
            onChange={(e) => setModelFiles(e.target.files ?? null)}
          />
        </label>
      </div>
    </form>
  )
}
