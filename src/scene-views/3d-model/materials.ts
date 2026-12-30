import * as THREE from "three/webgpu"
import { abs, clamp, max, mix, pow, tanh, varying, uv, floor, mod } from "three/tsl"
import { vec2, vec3, vec4 } from "three/tsl"
import { texture, instanceIndex, uniform } from "three/tsl"
import { Fn, If, Discard, instancedBufferAttribute } from "three/tsl"
import { isWebGPUBackend } from "@/utils/webgpu"
import { NEG_BASE, POS_BASE, ZERO_BASE } from "@/utils/colors"
import type { UserData } from "./layer-instanced"
import type { UserDataTextured } from "./layer-textured"

const baseZero = vec3(...normalizeColor(ZERO_BASE))
const basePos = vec3(...normalizeColor(POS_BASE))
const baseNeg = vec3(...normalizeColor(NEG_BASE))
const baseR = vec3(1, 0, 0)
const baseG = vec3(0, 1, 0)
const baseB = vec3(0, 0, 1)
const colorBases = [baseR, baseG, baseB]

export type StorageNode = THREE.StorageBufferNode<"float">

// per-object uniform: value is read from object.userData before each draw, so the material can be shared between layers
function objectUniform<T extends object>(key: keyof T & string) {
  return uniform(0).onObjectUpdate(({ object }) => getUserDataValue<T>(object, key))
}

function objectUniformUint<T extends object>(key: keyof T & string) {
  return uniform(0, "uint").onObjectUpdate(({ object }) => getUserDataValue<T>(object, key))
}

function getUserDataValue<T extends object>(object: THREE.Object3D | null, key: keyof T) {
  return object ? ((object.userData as T)[key] as number) : undefined
}

const texUniform = (key: keyof UserDataTextured & string) => objectUniform<UserDataTextured>(key)

export function getMaterial(
  hasColors: boolean,
  channelIdx: number,
  storageNode: StorageNode,
  scalesNode: StorageNode,
) {
  // instanced meshes can't share the node build anyway (three.js includes object.uuid in the cache key)
  return createActivationMaterial(hasColors, channelIdx, storageNode, scalesNode)
}

function createActivationMaterial(
  hasColors: boolean,
  channelIdx: number,
  storageNode: StorageNode,
  scalesNode: StorageNode,
) {
  const material = hasColors
    ? new THREE.MeshBasicNodeMaterial({ blending: THREE.AdditiveBlending })
    : new THREE.MeshStandardNodeMaterial()
  if (hasColors) setChannelOffset(material, channelIdx)
  material.colorNode = activationColor(hasColors, channelIdx, storageNode, scalesNode)
  return material
}

interface FnProps {
  object: THREE.Object3D
  renderer: THREE.WebGPURenderer
}

// Token models: the buffer has the raw values x and a scale per layer, so that only the new positions have to be
// written when the text grows (the scale changes with every token), see SceneActivations.
// Scale 0: the values are already normalized
function normalizedActivation(
  storageNode: StorageNode,
  scalesNode: StorageNode,
  idx: THREE.Node<"uint">,
) {
  const value = storageNode.element(idx).toVar()
  const scale = scalesNode.element(objectUniformUint<UserData>("layerIndex")).toVar()
  // clamp: tanh of large values can overflow on some GPUs
  const normalized = tanh(clamp(value.div(max(scale, 1e-7)), -10, 10))
  return scale.greaterThan(0).select(normalized, value)
}

function activationColor(
  hasColors: boolean,
  channelIdx: number,
  storageNode: StorageNode,
  scalesNode: StorageNode,
) {
  const posBase = hasColors ? colorBases[channelIdx] : basePos
  // @ts-expect-error function not fully typed
  return Fn(({ object, renderer: { backend } }: FnProps) => {
    const { instancedActivations } = object.userData as UserData
    const idx = instanceIndex.add(objectUniformUint<UserData>("bufferOffset"))
    const normalizedNode = isWebGPUBackend(backend)
      ? normalizedActivation(storageNode, scalesNode, idx) // uniformArray(activations.array) would also work for WebGL fallback, but is slow in compilation
      : instancedBufferAttribute<"float">(instancedActivations!)
    const baseNode = normalizedNode.greaterThanEqual(0.0).select<"vec3">(posBase, baseNeg)
    const srgbColor = mix(baseZero, baseNode, abs(normalizedNode))
    const vColor = pow(srgbColor, vec3(2.2))
    return varying(vColor) // compute in vertex stage
  })()
}

const sharedTextureMaterials = new WeakMap<StorageNode, Map<string, THREE.NodeMaterial>>()
const isShared = new WeakSet<THREE.Material>()

// WebGPU: all textured layers with the same buffer page share one material (per color channel),
// so three.js builds the node graph only once. Layer-specific values come from per-object uniforms.
// WebGL fallback samples a per-layer texture, so it needs a separate material for each layer.
export function getTextureMaterial(
  hasColors: boolean,
  channelIdx: number,
  storageNode: StorageNode,
  scalesNode: StorageNode,
  hasGaps: boolean, // between the kernels in Conv layers etc.
  shared: boolean,
) {
  const create = () =>
    createTextureMaterial(hasColors, channelIdx, storageNode, scalesNode, hasGaps)
  if (!shared) return create()
  let cache = sharedTextureMaterials.get(storageNode)
  if (!cache) {
    cache = new Map()
    sharedTextureMaterials.set(storageNode, cache)
  }
  const key = hasColors ? `color_${channelIdx}` : hasGaps ? "gaps" : "default"
  let material = cache.get(key)
  if (!material) {
    material = create()
    isShared.add(material)
    cache.set(key, material)
  }
  return material
}

export function releaseTextureMaterial(material: THREE.Material) {
  if (!isShared.has(material)) material.dispose()
}

function createTextureMaterial(
  hasColors: boolean,
  channelIdx: number,
  storageNode: StorageNode,
  scalesNode: StorageNode,
  hasGaps: boolean,
) {
  // opaque (the gaps are discarded): drawn front to back, so that covered layers don't have to be shaded
  const material = hasColors
    ? new THREE.MeshBasicNodeMaterial({ blending: THREE.AdditiveBlending })
    : new THREE.MeshStandardNodeMaterial()
  if (hasColors) setChannelOffset(material, channelIdx)
  material.colorNode = activationColorTexture(
    hasColors,
    channelIdx,
    storageNode,
    scalesNode,
    hasGaps,
  )
  return material
}

function activationColorTexture(
  hasColors: boolean,
  channelIdx: number,
  storageNode: StorageNode,
  scalesNode: StorageNode,
  hasGaps: boolean,
  cellGap = 1,
) {
  const posBase = hasColors ? colorBases[channelIdx] : basePos
  // @ts-expect-error function not fully typed
  return Fn(({ object, renderer: { backend } }: FnProps) => {
    // don't read layer-specific values from userData here, the material might be shared (use texUniform instead)
    const width = texUniform("width")
    const height = texUniform("height")
    const channels = texUniform("channels")

    const uvNode = uv()
    const texSize = vec2(texUniform("texWidth"), texUniform("texHeight"))
    // clamp: uv = 1 at the edges would be outside of the last cell
    const fragCoord = clamp(floor(uvNode.mul(texSize)), vec2(0), texSize.sub(1))

    const tileWidth = width.add(cellGap)
    const tileHeight = height.add(cellGap)

    const tileX = floor(fragCoord.x.div(tileWidth))
    const tileY = floor(fragCoord.y.div(tileHeight))
    const channel = floor(tileY.mul(texUniform("gridCols")).add(tileX))

    // without gaps: no discard, it would prevent hidden surface removal on tile-based GPUs (Apple, mobile)
    if (hasGaps) If(channel.greaterThanEqual(channels), () => Discard())

    const localX = floor(mod(fragCoord.x, tileWidth))
    const localY = floor(mod(fragCoord.y, tileHeight))

    if (hasGaps) {
      If(localX.greaterThanEqual(width), () => Discard())
      If(localY.greaterThanEqual(height), () => Discard())
    }

    /*
    return vec3(  // DEBUG: use this to visualize the grid
      channel.div(channels),
      localX.div(width),
      localY.div(height)
    )
    */

    // Token models: the rows are the positions of the text in a ring buffer, the first one can be in any slot (see
    // TokenWindow). Other models: always 0
    const startSlot = scalesNode.element(objectUniformUint<UserDataTextured>("startSlotIndex"))
    const row = isWebGPUBackend(backend) ? mod(localY.add(startSlot), height) : localY

    const idx = row.mul(width.mul(channels)).add(localX.mul(channels)).add(channel)

    // uint: offsets in a shared buffer page can exceed float precision (2^24)
    const idxWithOffset = idx.toUint().add(objectUniformUint<UserDataTextured>("bufferOffset"))
    // WebGPU can pick the value directly from the storage buffer, WebGL needs precomputed texture
    const normalizedNode = isWebGPUBackend(backend)
      ? normalizedActivation(storageNode, scalesNode, idxWithOffset)
      : texture((object.userData as UserDataTextured).actTexture).r // TODO: find a way to use activations w/ idx (bufferAttribute/uniformArray) in WebGL

    if (hasGaps && !isWebGPUBackend(backend)) {
      If(normalizedNode.lessThanEqual(-900.0), () => {
        // -999.0 used as marker for empty (transparent) pixels
        Discard()
      })
    }

    const baseNode = normalizedNode.greaterThanEqual(0.0).select<"vec3">(posBase, baseNeg)
    const srgbColor = mix(baseZero, baseNode, abs(normalizedNode))
    const colorNode = pow(srgbColor, vec3(2.2))
    return colorNode
  })()
}

// color channels are at the same position and blended additively (drawn in reversed order, see renderOrder):
// the depth bias lets the later channels pass the depth test from every side, without z-fighting
function setChannelOffset(material: THREE.Material, channelIdx: number) {
  material.polygonOffset = true
  material.polygonOffsetUnits = channelIdx - 2 // less than the offset of the layer hover box
}

// https://github.com/pmndrs/drei/blob/master/src/materials/DiscardMaterial.tsx
const discardMaterial = new THREE.NodeMaterial()
discardMaterial.transparent = true
discardMaterial.colorNode = vec4(0, 0, 0, 0)

function normalizeColor(arr: number[]) {
  return new THREE.Color(...arr.map((v) => v / 255))
}
