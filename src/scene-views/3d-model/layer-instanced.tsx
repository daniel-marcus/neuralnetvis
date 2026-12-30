import { memo, useLayoutEffect, useMemo, useRef } from "react"
import * as THREE from "three/webgpu"
import { useSceneStore } from "@/store"
import { useNeuronInteractions } from "./interactions"
import { getNeuronPos, getNeuronSize, type MeshParams } from "@/neuron-layers/layout"
import { NeuronLabels } from "./label"
import { getMaterial } from "./materials"
import { useLayerActivations } from "@/model/activations"
import { YPointer } from "./pointer"
import { useIsWebGPU } from "@/utils/webgpu"
import { getChannelValues } from "@/neuron-layers/layers"
import type { MeshRef, NeuronLayer } from "@/neuron-layers/types"
import type { Pos } from "@/scene-views/3d-model/utils"

type InstancedLayerProps = NeuronLayer & {
  channelIdx: number
  visible: boolean
  measureRef: React.RefObject<THREE.Mesh | null>
}

export interface UserData {
  bufferOffset: number // start index in the shared activations storage buffer (WebGPU)
  layerIndex: number // index of the layer's scale, see normalizedActivation in materials.ts
  instancedActivations?: THREE.InstancedBufferAttribute // WebGL fallback
}

export const InstancedLayer = memo(function InstancedLayer(props: InstancedLayerProps) {
  const { meshParams, hasColorChannels, hasLabels, numNeurons } = props
  const { channelIdx, meshRefs, measureRef } = props
  const units = hasColorChannels ? numNeurons / 3 : numNeurons
  const meshRef = meshRefs[channelIdx]
  const positions = useNeuronPositions(props, meshRef)
  const [material, userData] = useColors(props, channelIdx)
  const eventHandlers = useNeuronInteractions(props.index, channelIdx)
  const renderOrder = hasColorChannels ? -1 - channelIdx : undefined // reversed render order for color blending, before the other layers
  return (
    <>
      <group ref={measureRef}>
        <instancedMesh
          ref={meshRef}
          name={`${props.lid}_channel_${channelIdx}`}
          args={[meshParams.geometry, material, units]}
          renderOrder={renderOrder}
          userData={userData}
          visible={props.visible}
          {...eventHandlers}
        />
      </group>
      {hasLabels && (
        <group visible={props.visible}>
          {getLabeledNeurons(positions, numNeurons).map((i) => (
            <NeuronLabels
              key={i}
              layer={props}
              neuronIdx={i}
              position={positions.get(i).pos}
              size={meshParams.labelSize}
              overrideText={
                i === positions.firstHidden
                  ? `(+${numNeurons - MAX_OUTPUT_NEURONS} more ...)`
                  : undefined
              }
            />
          ))}
        </group>
      )}
      {props.layerPos === "output" && <YPointer outputLayer={props} positions={positions} />}
    </>
  )
})

export function useNeuronSpacing(meshParams: MeshParams) {
  const neuronSpacing = useSceneStore((s) => s.vis.neuronSpacing)
  return useMemo(() => getNeuronSize(meshParams, neuronSpacing), [meshParams, neuronSpacing])
}

export interface PosObj {
  pos: Pos
  isHidden?: boolean
}

// Ranked output layers (more than 10 neurons) show only the 5 most active ones, the others are hidden in one
// slot below them. Their positions are looked up instead of stored: a new ranking (every generated token)
// changes only the shown ones (GPT-2: 10 of 50257, LFM2.5: of 65536)
export interface NeuronPositions {
  get: (neuronIdx: number) => PosObj
  shown?: number[] // ranked: the shown neurons by rank, undefined: all
  firstHidden?: number // ranked: the hidden neuron with the label for all hidden ones
}

const OUTPUT_TRUNC_THRESHOLD = 10
const MAX_OUTPUT_NEURONS = 5

// ranked: the shown neurons and the label of the hidden ones, otherwise all
function getLabeledNeurons({ shown, firstHidden }: NeuronPositions, numNeurons: number) {
  if (!shown) return Array.from({ length: numNeurons }, (_, i) => i)
  return firstHidden === undefined ? shown : [...shown, firstHidden]
}

function useNeuronPositions(props: NeuronLayer, meshRef: MeshRef) {
  const { layerPos, meshParams, outputShape, hasColorChannels } = props
  const { spacedSize } = useNeuronSpacing(meshParams)
  const [, h, w = 1, _channels = 1] = outputShape
  const tempObj = useMemo(() => new THREE.Object3D(), [])

  const c = hasColorChannels ? 1 : _channels // for color channels: channel separation is done on layer level

  // TODO: layer activations don't get updated with WebGPU ...
  const layerActivations = useLayerActivations(props.index)
  // sort neurons by activation for output layers w/ many neurons
  const shouldSort = layerPos === "output" && h > OUTPUT_TRUNC_THRESHOLD
  // ranks of the shown neurons only, the others are hidden (single pass instead of sorting, GPT-2: 50257)
  const idxMap = useMemo(() => {
    const acts = layerActivations?.activations
    if (!shouldSort || !acts) return
    const top: number[] = [] // neuron indices, sorted by activation
    for (let i = 0; i < acts.length; i++) {
      if (top.length === MAX_OUTPUT_NEURONS && acts[i] <= acts[top.at(-1)!]) continue
      const rank = top.findIndex((j) => acts[i] > acts[j])
      top.splice(rank === -1 ? top.length : rank, 0, i)
      if (top.length > MAX_OUTPUT_NEURONS) top.pop()
    }
    return new Map(top.map((neuronIdx, rank) => [neuronIdx, rank]))
  }, [layerActivations, shouldSort])

  const numPositions = h * w * c
  const positions: NeuronPositions = useMemo(() => {
    if (!shouldSort) {
      const arr = Array.from({ length: numPositions }, (_, i) => ({
        pos: getNeuronPos(i, layerPos, h, w, c, spacedSize),
      }))
      return { get: (i) => arr[i] }
    }
    // slots 0 .. MAX - 1: the shown neurons by rank, slot MAX: all hidden ones
    const slots = Array.from({ length: MAX_OUTPUT_NEURONS + 1 }, (_, slot) => ({
      pos: getNeuronPos(slot, layerPos, MAX_OUTPUT_NEURONS + 1, w, c, spacedSize),
      isHidden: slot === MAX_OUTPUT_NEURONS,
    }))
    // without activations: the first neurons
    const getRank = (i: number) => (idxMap ? idxMap.get(i) : i < MAX_OUTPUT_NEURONS ? i : undefined)
    const shown = idxMap
      ? [...idxMap.keys()]
      : Array.from({ length: MAX_OUTPUT_NEURONS }, (_, i) => i)
    let firstHidden: number | undefined = 0
    while (firstHidden < numPositions && getRank(firstHidden) !== undefined) firstHidden++
    if (firstHidden === numPositions) firstHidden = undefined
    return {
      get: (i) => slots[getRank(i) ?? MAX_OUTPUT_NEURONS],
      shown,
      firstHidden,
    }
  }, [layerPos, spacedSize, h, w, c, numPositions, idxMap, shouldSort])

  // has to be useLayoutEffect, otherwise raycasting probably won't work
  // sorted output layer: a new ranking only moves the previously and the newly shown neurons (GPT-2: 10 of
  // 50257), the hidden ones stay in place. Otherwise (new layout or mesh) all neurons are updated
  const lastUpdate = useRef<{ mesh: THREE.InstancedMesh; layout: string; shown?: number[] }>(
    undefined,
  )
  useLayoutEffect(() => {
    const mesh = meshRef.current
    if (!mesh) return
    const layout = `${layerPos}_${spacedSize}_${h}_${w}_${c}`
    const { shown } = positions
    const last = lastUpdate.current
    const lastShown = last?.mesh === mesh && last.layout === layout ? last.shown : undefined
    const isNewRanking = !!shown && !!lastShown
    const moved = isNewRanking
      ? new Set([...lastShown, ...shown])
      : Array.from({ length: numPositions }, (_, i) => i)
    for (const i of moved) {
      tempObj.position.set(...positions.get(i).pos)
      // if (position.isHidden) tempObj.scale.set(0, 0, 0)
      // else tempObj.scale.set(1, 1, 1)
      tempObj.updateMatrix()
      mesh.setMatrixAt(i, tempObj.matrix)
      if (isNewRanking) mesh.instanceMatrix.addUpdateRange(i * 16, 16) // upload only these matrices
    }
    mesh.instanceMatrix.needsUpdate = true
    lastUpdate.current = { mesh, layout, shown }
  }, [meshRef, tempObj, positions, numPositions, layerPos, spacedSize, h, w, c])

  // for measuring (useSize) & raycasting with the new layout. Not when only the ranking changes (output layer):
  // the shown neurons swap places, the bounds stay the same
  const isRanked = !!idxMap
  useLayoutEffect(() => {
    meshRef.current?.computeBoundingBox()
    meshRef.current?.computeBoundingSphere()
    // oxlint-disable-next-line react/exhaustive-effect-dependencies -- measure again after layout changes
  }, [meshRef, layerPos, spacedSize, h, w, c, isRanked])

  return positions
}

export function useColors(props: NeuronLayer, channelIdx: number) {
  const { index, page, scales, bufferOffset, hasColorChannels, numNeurons } = props
  const isWebGPU = useIsWebGPU()
  const material = useMemo(
    () => getMaterial(hasColorChannels, channelIdx, page.storageNode, scales.storageNode),
    [hasColorChannels, channelIdx, page, scales],
  )
  // WebGPU: the values are only in the storage buffer
  const numChannels = hasColorChannels ? 3 : 1
  const colorArray = useMemo(() => {
    if (isWebGPU) return
    return getChannelValues({ page, bufferOffset, numNeurons }, channelIdx, numChannels)
  }, [isWebGPU, page, bufferOffset, numNeurons, channelIdx, numChannels])
  const channelOffset = hasColorChannels ? channelIdx * (numNeurons / 3) : 0
  const userData: UserData = useMemo(
    () => ({
      bufferOffset: bufferOffset + channelOffset,
      layerIndex: index,
      instancedActivations: colorArray && new THREE.InstancedBufferAttribute(colorArray, 1),
    }),
    [bufferOffset, channelOffset, index, colorArray],
  )
  return [material, userData] as const
}
