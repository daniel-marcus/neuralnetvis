import { memo, useMemo, useRef } from "react"
import * as THREE from "three/webgpu"
import { useFrame, useThree } from "@react-three/fiber"
import { useSpring, config } from "@react-spring/web"
import { useSceneStore } from "@/store"
import { useAnimatedPosition, useIsClose } from "@/scene-views/3d-model/utils"
import { LayerInteractions } from "./interactions"
import { LayerLabel } from "./layer-label"
import { useDidMount, usePrevious } from "@/utils/helpers"
import { InstancedLayer, useNeuronSpacing } from "./layer-instanced"
import { TexturedLayer } from "./layer-textured"
import { TokenLayer } from "./layer-token"
import { useIsScreen } from "@/utils/screen"
import { getGridSize } from "@/neuron-layers/layout"
import type { NeuronLayer } from "@/neuron-layers/types"

interface LayerProps extends NeuronLayer {
  visibleLayers: NeuronLayer[]
}

export const Layer = memo(function Layer(props: LayerProps) {
  const measureRef = useRef<THREE.Mesh | null>(null)
  const { hasColorChannels } = props
  const separateChannels = hasColorChannels ? 3 : 1
  return (
    <LayerScaler {...props}>
      <LayerInteractions {...props} measureRef={measureRef} />
      <LayerLabel index={props.index} layerType={props.layerType} measureRef={measureRef} />
      {Array.from({ length: separateChannels }).map((_, i) => (
        <ColorChannelShifter {...props} channelIdx={i} key={i}>
          <LodComp {...props} channelIdx={i} measureRef={measureRef} />
        </ColorChannelShifter>
      ))}
    </LayerScaler>
  )
})

interface ColorChannelShifterProps extends LayerProps {
  channelIdx: number
  children: React.ReactNode
}

function ColorChannelShifter({ children, ...props }: ColorChannelShifterProps) {
  const groupRef = useGroupPosition(props, props.channelIdx)
  return (
    <group ref={groupRef} name={`group_${props.lid}_${props.channelIdx}`}>
      <group ref={props.groupRefs[props.channelIdx]}>{children}</group>
    </group>
  )
}

const SPLIT_OFFSET_X = 0.1
const cameraPos = new THREE.Vector3()

function useGroupPosition(layer: NeuronLayer, chnlIdx = 0) {
  // only used for color channels
  const { meshParams, hasColorChannels } = layer
  const numChannels = hasColorChannels ? 3 : 1
  const { spacedSize } = useNeuronSpacing(meshParams)
  const splitColors = useSceneStore((s) => s.vis.splitColors)
  const [, h, w = 1] = layer.outputShape
  const position = useMemo(() => {
    const [gHeight] = getGridSize(h, w, spacedSize, spacedSize)
    const splitY = -chnlIdx * gHeight + (numChannels - 1) * gHeight * 0.5
    // channels at the same position don't need offsets: see polygonOffset in materials
    return hasColorChannels && splitColors ? [0, splitY, 0] : [0, 0, 0] // spread on y-axis
  }, [chnlIdx, numChannels, spacedSize, splitColors, h, w, hasColorChannels])
  const groupRef = useAnimatedPosition(position, 0.1)
  // split colors (incl. the transition): the channels overlap at different positions, which causes z-fighting.
  // the outer channels are moved on the x-axis as long as they are displaced, the first one towards the camera
  useFrame(({ camera }) => {
    const group = groupRef.current
    if (!hasColorChannels || !group?.parent) return
    if (!group.position.y) {
      group.position.x = 0
      return
    }
    const isFrontView = group.parent.worldToLocal(cameraPos.copy(camera.position)).x < 0
    group.position.x = (chnlIdx - 1) * SPLIT_OFFSET_X * (isFrontView ? 1 : -1)
  })
  return groupRef
}

interface LayerScalerProps extends LayerProps {
  children: React.ReactNode
}

function LayerScaler(props: LayerScalerProps) {
  const [posRef, visibleIdx] = useLayerPos(props)
  const isFlatView = useSceneStore((s) => s.vis.flatView)
  const { isFocussed, wasFocussed, hasFocussed } = useFocussed(props.index)
  const isExcluded = useIsExcluded(props)
  const invisible = isExcluded || (isFlatView && !isFocussed) || visibleIdx < 0
  const showHiddenLayers = useSceneStore((s) => s.vis.showHiddenLayers)
  const isLargeInput = props.layerPos === "input" && props.numNeurons >= 96 * 96 * 3
  const scale = invisible
    ? 0.0001
    : hasFocussed && !isFocussed
      ? 0.2
      : isLargeInput && !showHiddenLayers
        ? (1 / Math.sqrt(props.numNeurons / 3)) * 96 // scale down large input layers
        : 1
  const duration =
    isExcluded || visibleIdx < 0 || (isFlatView && !isFocussed && !wasFocussed) ? 0 : undefined // default spring
  useDynamicScale(posRef, scale, duration)
  return (
    <group ref={posRef} visible={visibleIdx >= 0}>
      {props.children}
    </group>
  )
}

interface LodCompProps extends NeuronLayer {
  channelIdx: number
  measureRef: React.RefObject<THREE.Mesh | null>
}

const MAX_CLOSE_INSTANCED = 5

function LodComp(props: LodCompProps) {
  // Level-of-Detail rendering: use less expensive TexturedLayer for distant & large layers

  const isMultiDim = (props.outputShape[2] ?? 1) > 1
  const { isFocussed, hasFocussed } = useFocussed(props.index)
  const isTokenInput = useSceneStore((s) => props.layerPos === "input" && !!s.ds?.tokenizerName)
  const isScrolling = useSceneStore((s) => s.isScrolling)
  const isScreenSm = useIsScreen("sm")
  const alwaysInstanced = props.layerPos === "output" || !isMultiDim || props.numNeurons <= 3072
  const alwaysTextured = isScreenSm
    ? !alwaysInstanced && props.numNeurons > 50000 // large layers: prefer less expensive TexturedLayer
    : !alwaysInstanced // mobile: use mainly TexturedLayer and avoid duplicate layers
  const canSwitch = !alwaysInstanced && !alwaysTextured
  // limit the number of close layers rendered as InstancedLayer (expensive with many layers, e.g. after "show hidden")
  const isClose = useIsClose(props.measureRef, 40, canSwitch ? MAX_CLOSE_INSTANCED : Infinity)
  const showInstanced =
    alwaysInstanced ||
    (!alwaysTextured && ((isFocussed && !isScrolling) || (isClose && !hasFocussed && !isScrolling)))
  if (isTokenInput) return <TokenLayer {...props} />
  return (
    <>
      {!alwaysTextured && <InstancedLayer {...props} visible={showInstanced} />}
      {!alwaysInstanced && <TexturedLayer {...props} visible={!showInstanced} />}
    </>
  )
}

function useFocussed(layerIdx: number) {
  const focussedIdx = useSceneStore((s) => s.focussedLayerIdx)
  const isFocussed = focussedIdx === layerIdx
  const wasFocussed = usePrevious(isFocussed)
  const hasFocussed = typeof focussedIdx === "number"
  return { isFocussed, wasFocussed, hasFocussed }
}

function useLayerPos(layer: LayerProps) {
  const { visibleLayers } = layer
  const visibleIdx = visibleLayers.findIndex((l) => l.index === layer.index)
  const { xShift, yShift, zShift } = useSceneStore((s) => s.vis)

  const position = useMemo(() => {
    if (visibleIdx < 0) return [0, 0, 0]
    const getCoord = (shift: number) =>
      visibleIdx * shift + (visibleLayers.length - 1) * shift * -0.5
    return [getCoord(xShift), getCoord(yShift), getCoord(zShift)]
  }, [visibleIdx, visibleLayers.length, xShift, yShift, zShift])

  const ref = useAnimatedPosition(position, 0.1)

  return [ref, visibleIdx] as const
}

function useIsExcluded(layer?: NeuronLayer) {
  const excludedLayers = useSceneStore((s) => s.vis.excludedLayers)
  return excludedLayers.includes(layer?.tfLayer.name ?? "")
}

function useDynamicScale(
  ref: React.RefObject<THREE.Mesh | null>,
  scale: number = 1,
  duration?: number,
) {
  const invalidate = useThree((t) => t.invalidate)
  const [, didMount] = useDidMount(ref)
  // would use @react-spring/three, but that breaks @react-spring/web:
  // https://github.com/pmndrs/react-spring/issues/1586
  useSpring({
    scale: didMount ? scale : 1,
    config: typeof duration === "number" ? { duration } : config.default,
    onChange: ({ value }) => {
      const val = value.scale
      ref.current?.scale.set(val, val, val)
      invalidate()
    },
  })
}
