import { useRef } from "react"
import { useGlobalStore, useSceneStore } from "@/store"
import { useKeyCommand } from "@/utils/key-command"
import { DirectionalLightHelper, type DirectionalLight } from "three/webgpu"
import { useHelper } from "@react-three/drei"

const HELPER_SIZE = 100

// directional lights: same light for all layers, no matter how long the model is (LFM3: x = +-1900)
export const Lights = () => {
  const ref1 = useRef<DirectionalLight>(null!)
  const ref2 = useRef<DirectionalLight>(null!)
  const isDebug = useGlobalStore((s) => s.isDebug)
  useHelper(isDebug && ref1, DirectionalLightHelper, HELPER_SIZE)
  useHelper(isDebug && ref2, DirectionalLightHelper, HELPER_SIZE)
  const lightsOn = useSceneStore((s) => s.vis.lightsOn)
  const lightIntensity = useSceneStore((s) => s.vis.lightIntensity)
  const toggleLights = useSceneStore((s) => s.vis.toggleLights)
  useKeyCommand("L", toggleLights)
  return (
    <>
      <ambientLight
        intensity={Math.PI * 0.7} // 1
      />
      <directionalLight
        ref={ref1}
        position={[-1500, 800, -20]}
        intensity={lightsOn ? lightIntensity * Math.PI : 0}
      />
      <directionalLight
        ref={ref2}
        position={[1500, -800, 20]}
        intensity={Math.PI * 0.8}
        color="#ff0000"
      />
    </>
  )
}
