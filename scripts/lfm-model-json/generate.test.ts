import { describe, expect, it } from "vitest"
import lfm2Json from "../../public/models/lfm2.5-350m/model.json"
import lfm3Json from "../../public/models/lfm3-1.7b/model.json"
import { generateLfmModelJson, type LfmConfig } from "./generate"

const lfm2: LfmConfig = {
  name: "lfm2.5-350m",
  seqLen: 256,
  vocabSize: 65536,
  hiddenDim: 1024,
  ffDim: 4608,
  numHeads: 16,
  numKeyValueHeads: 8,
  headDim: 64,
  convKernelSize: 3,
  normEpsilon: 1e-5,
  layerTypes: [..."ccAccAccAcAcAcAc"].map((c) => (c === "A" ? "full_attention" : "conv")),
  rope: { full_attention: { theta: 1e6 } },
}

interface Layer {
  name: string
  inbound_nodes: unknown[][][]
}

// Keras numbers the layers without a name (add_32, ...): all names by position
function normalizeNames(topology: unknown) {
  const { config } = topology as { config: { layers: Layer[] } }
  let json = JSON.stringify(config)
  for (const [i, { name }] of config.layers.entries()) {
    if (!/^(block_|token_|final_)/.test(name) || name.endsWith("_add")) {
      json = json.replaceAll(`"${name}"`, `"layer_${i}"`)
    }
  }
  return JSON.parse(json)
}

describe("generateLfmModelJson", () => {
  it("should give the same model as the conversion from Keras (LFM2.5)", () => {
    const generated = generateLfmModelJson(lfm2)
    expect(normalizeNames(generated.modelTopology)).toEqual(normalizeNames(lfm2Json.modelTopology))
    expect(generated.weightsManifest.flatMap((g) => g.weights)).toEqual(
      lfm2Json.weightsManifest.flatMap((g) => g.weights),
    )
  })

  it("should have the options of LFM3", () => {
    const { layers } = lfm3Json.modelTopology.config as unknown as {
      layers: { name: string; class_name: string; config: Record<string, unknown> }[]
    }
    const attention = layers.filter((l) => l.class_name === "RotaryGroupQueryAttention")
    const getBlocks = (isSliding: boolean) =>
      attention
        .filter((l) => "sliding_window" in l.config === isSliding)
        .map((l) => Number(l.name.split("_")[1]))
    expect(getBlocks(false)).toEqual([2, 6, 10, 14, 18, 22])
    expect(getBlocks(true)).toEqual([4, 8, 12, 16, 20])
    expect(attention[0].config).toMatchObject({
      rope_max_wavelength: 1e6,
      rope_partial_factor: 0.5,
      use_head_gate: true,
    })
    expect(attention[1].config).toMatchObject({
      rope_max_wavelength: 1e4,
      sliding_window: 256,
      use_head_gate: true,
    })
    expect(attention[1].config).not.toHaveProperty("rope_partial_factor")
    expect(layers.filter((l) => l.name.includes("_post_"))).toHaveLength(48)
  })
})
