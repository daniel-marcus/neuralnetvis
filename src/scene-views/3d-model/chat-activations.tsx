import { useEffect } from "react"
import throttle from "lodash.throttle"
import { useThree } from "@react-three/fiber"
import { useSceneStore } from "@/store"
import { setSceneTap } from "@/components/chat/session"
import { hasPlaceholders } from "@/model/packed/placeholder"
import { SceneTap } from "@/model/scene-tap"
import { isWebGPUBackend, useBackend } from "@/utils/webgpu"
import type { NeuronLayer } from "@/neuron-layers"

const RENDER_INTERVAL = 50 // ms, not with every token: rendering and the model share the GPU

// Split view: the activations come from the chat, instead of ActivationUpdater
export function ChatActivations({ layers }: { layers: NeuronLayer[] }) {
  const model = useSceneStore((s) => s.model)
  const ds = useSceneStore((s) => s.ds)
  const hasRendered = useSceneStore((s) => s.hasRendered)
  const setCustomSample = useSceneStore((s) => s.setCustomSample)
  const setActivations = useSceneStore((s) => s.setActivations)
  const setVisConfig = useSceneStore((s) => s.vis.setConfig)
  const backend = useBackend()
  const invalidate = useThree((s) => s.invalidate)

  useEffect(() => setVisConfig({ showHiddenLayers: true }), [setVisConfig])

  useEffect(() => {
    const tokenizer = ds?.tokenizer
    if (!model || !tokenizer || !hasRendered || hasPlaceholders(model)) return
    if (!isWebGPUBackend(backend)) return
    const pad = tokenizer.encodeDict["<PAD>"] ?? 0
    const render = throttle(() => invalidate(), RENDER_INTERVAL)
    const tap = new SceneTap(model, layers, backend, {
      onWrite: render,
      onText: (tokens) => {
        const X = [...tokens, ...Array<number>(ds.inputDims[0] - tokens.length).fill(pad)]
        setCustomSample({ X, index: Date.now() })
      },
      onOutput: (layer, activations) => setActivations({ [layer.index]: { activations } }),
      onClear: (outputLayer) => {
        setCustomSample(undefined)
        if (outputLayer) setActivations({ [outputLayer.index]: {} })
      },
    })
    setSceneTap(model, tap)
    return () => {
      setSceneTap(model)
      tap.dispose()
      render.cancel()
    }
  }, [model, ds, layers, backend, hasRendered, invalidate, setCustomSample, setActivations])

  return null
}
