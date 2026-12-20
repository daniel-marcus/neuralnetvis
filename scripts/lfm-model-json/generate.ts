import type * as tf from "@tensorflow/tfjs"

// model.json (tfjs layers format) of LFM2 and LFM3 models from their config, without weights: the same layers as
// the Keras model in ml-notebooks/lfm2.py, which would need all weights as float32 in memory. The weights come from
// model.safetensors, see src/model/safetensors/lfm2.ts (layer names: block_{i}_{part})

type LayerType = "conv" | "full_attention" | "sliding_attention"
type AttentionType = Exclude<LayerType, "conv">

export interface LfmConfig {
  name: string
  seqLen: number // input shape, the weights don't depend on it (RoPE)
  vocabSize: number
  hiddenDim: number
  ffDim: number
  numHeads: number
  numKeyValueHeads: number
  headDim: number
  convKernelSize: number
  normEpsilon: number
  layerTypes: LayerType[]
  rope: Partial<Record<AttentionType, { theta: number; partialFactor?: number }>>
  slidingWindow?: number
  hasPostNorms?: boolean // LFM3: norms after the operator and the MLP ("sandwich")
  hasHeadGate?: boolean // LFM3: attention with a gate per head
}

// config.json on Hugging Face
export interface Lfm3HfConfig {
  model_type: string
  vocab_size: number
  hidden_size: number
  intermediate_size: number
  num_attention_heads: number
  num_key_value_heads: number
  head_dim: number
  conv_L_cache: number
  conv_bias: boolean
  norm_eps: number
  layer_types: string[]
  rope_parameters: Partial<
    Record<string, { rope_theta: number; rope_type: string; partial_rotary_factor?: number }>
  >
  sliding_window: number
  use_sandwich_norm: boolean
  tie_word_embeddings: boolean
}

export function fromLfm3Config(config: Lfm3HfConfig, name: string, seqLen: number): LfmConfig {
  const ropes = Object.entries(config.rope_parameters)
  if (
    config.model_type !== "lfm3" ||
    config.conv_bias ||
    !config.tie_word_embeddings ||
    ropes.some(([, rope]) => rope?.rope_type !== "default")
  ) {
    throw new Error("Unsupported config (only lfm3, no biases, tied embeddings, default RoPE)")
  }
  return {
    name,
    seqLen,
    vocabSize: config.vocab_size,
    hiddenDim: config.hidden_size,
    ffDim: config.intermediate_size,
    numHeads: config.num_attention_heads,
    numKeyValueHeads: config.num_key_value_heads,
    headDim: config.head_dim,
    convKernelSize: config.conv_L_cache,
    normEpsilon: config.norm_eps,
    layerTypes: config.layer_types as LayerType[],
    rope: Object.fromEntries(
      ropes.map(([type, rope]) => [
        type,
        { theta: rope!.rope_theta, partialFactor: rope!.partial_rotary_factor },
      ]),
    ),
    slidingWindow: config.sliding_window,
    hasPostNorms: config.use_sandwich_norm,
    hasHeadGate: true,
  }
}

type Node = [layerName: string, nodeIdx: number, tensorIdx: number, kwargs: object]

const KERNEL_INITIALIZER = {
  class_name: "VarianceScaling",
  config: { scale: 1, mode: "fan_avg", distribution: "uniform", seed: null },
}

export function generateLfmModelJson(config: LfmConfig): tf.io.ModelJSON {
  const { hiddenDim, ffDim, numHeads, numKeyValueHeads, headDim, convKernelSize } = config
  const layers: { name: string; class_name: string; config: object; inbound_nodes: Node[][] }[] = []
  const weights: tf.io.WeightsManifestEntry[] = []

  const addWeight = (name: string, shape: number[]) =>
    void weights.push({ name, shape, dtype: "float32" })

  // returns the name of the layer, the inputs are the names of previous layers
  function add(name: string, className: string, inputs: string[], args: object, kwargs = {}) {
    layers.push({
      name,
      class_name: className,
      config: { name, trainable: true, ...args },
      inbound_nodes: [inputs.map((input) => [input, 0, 0, kwargs])],
    })
    return name
  }

  function addNorm(name: string, input: string) {
    addWeight(`${name}/scale`, [hiddenDim])
    return add(name, "RMSNormalization", [input], { axis: -1, epsilon: config.normEpsilon })
  }

  function addDense(
    name: string,
    input: string,
    inDim: number,
    units: number,
    activation?: string,
  ) {
    addWeight(`${name}/kernel`, [inDim, units])
    return add(name, "Dense", [input], {
      units,
      activation: activation ?? "linear",
      use_bias: false,
      kernel_initializer: KERNEL_INITIALIZER,
      bias_initializer: { class_name: "Zeros", config: {} },
      kernel_regularizer: null,
      bias_regularizer: null,
      activity_regularizer: null,
      kernel_constraint: null,
      bias_constraint: null,
    })
  }

  // gated short convolution: C * conv(B * x), causal
  function addConv(block: string, input: string) {
    const [b, x] = ["b", "x"].map((part) =>
      addDense(`${block}_conv_${part}`, input, hiddenDim, hiddenDim),
    )
    const bx = add(`${block}_conv_bx`, "Multiply", [b, x], {})
    const padded = add(`${block}_conv_padding`, "ZeroPadding1D", [bx], {
      padding: [convKernelSize - 1, 0],
    })
    const c = addDense(`${block}_conv_c`, input, hiddenDim, hiddenDim)
    addWeight(`${block}_conv/depthwise_kernel`, [convKernelSize, hiddenDim, 1])
    const conv = add(`${block}_conv`, "DepthwiseConv1D", [padded], {
      kernel_size: [convKernelSize],
      depth_multiplier: 1,
      strides: [1],
      dilation_rate: [1],
      padding: "valid",
      activation: "linear",
      use_bias: false,
    })
    const cy = add(`${block}_conv_cy`, "Multiply", [c, conv], {})
    return addDense(`${block}_conv_out`, cy, hiddenDim, hiddenDim)
  }

  function addAttention(block: string, input: string, type: AttentionType) {
    const rope = config.rope[type]
    if (!rope) throw new Error(`No RoPE parameters for ${type}`)
    const { slidingWindow } = config
    if (type === "sliding_attention" && !slidingWindow) throw new Error("No size of the window")
    const name = `${block}_attention`
    // in the order of RotaryGroupQueryAttention.build
    addWeight(`${name}/query/kernel`, [hiddenDim, numHeads, headDim])
    addWeight(`${name}/key/kernel`, [hiddenDim, numKeyValueHeads, headDim])
    addWeight(`${name}/value/kernel`, [hiddenDim, numKeyValueHeads, headDim])
    addWeight(`${name}/attention_output/kernel`, [numHeads, headDim, hiddenDim])
    addWeight(`${name}/query_norm/scale`, [headDim])
    addWeight(`${name}/key_norm/scale`, [headDim])
    if (config.hasHeadGate) addWeight(`${name}/gate/kernel`, [hiddenDim, numHeads])
    const args = {
      head_dim: headDim,
      num_query_heads: numHeads,
      num_key_value_heads: numKeyValueHeads,
      use_bias: false,
      rope_max_wavelength: rope.theta,
      qk_norm_epsilon: config.normEpsilon,
      ...(rope.partialFactor && { rope_partial_factor: rope.partialFactor }),
      ...(config.hasHeadGate && { use_head_gate: true }),
      ...(type === "sliding_attention" && { sliding_window: slidingWindow }),
    }
    const kwargs = { use_causal_mask: true }
    return add(name, "RotaryGroupQueryAttention", [input], args, kwargs)
  }

  // SwiGLU MLP: down(silu(gate(h)) * up(h))
  function addMlp(block: string, input: string) {
    const gate = addDense(`${block}_ffn_gate`, input, hiddenDim, ffDim, "silu")
    const up = addDense(`${block}_ffn_up`, input, hiddenDim, ffDim)
    const gated = add(`${block}_ffn_gated`, "Multiply", [gate, up], {})
    return addDense(`${block}_ffn_down`, gated, ffDim, hiddenDim)
  }

  const input = "input_layer"
  layers.push({
    name: input,
    class_name: "InputLayer",
    config: {
      batch_input_shape: [null, config.seqLen],
      dtype: "int32",
      sparse: false,
      name: input,
    },
    inbound_nodes: [],
  })
  const embedding = add("token_embedding", "ReversibleEmbedding", [input], {
    input_dim: config.vocabSize,
    output_dim: hiddenDim,
    embeddings_initializer: {
      class_name: "RandomUniform",
      config: { minval: -0.05, maxval: 0.05, seed: null },
    },
  })
  addWeight(`${embedding}/embeddings`, [config.vocabSize, hiddenDim])

  let x = embedding
  for (const [i, type] of config.layerTypes.entries()) {
    const block = `block_${i}`
    const addPostNorm = (part: string, h: string) =>
      config.hasPostNorms ? addNorm(`${block}_post_${part}_norm`, h) : h
    const normed = addNorm(`${block}_operator_norm`, x)
    const h = type === "conv" ? addConv(block, normed) : addAttention(block, normed, type)
    x = add(`${block}_operator_add`, "Add", [x, addPostNorm("operator", h)], {})
    const mlp = addMlp(block, addNorm(`${block}_ffn_norm`, x))
    x = add(`${block}_ffn_add`, "Add", [x, addPostNorm("ffn", mlp)], {})
  }
  const finalNorm = addNorm("final_norm", x)
  // tied weights: the 2nd call of the embedding layer gives the logits
  layers.find((l) => l.name === embedding)!.inbound_nodes.push([[finalNorm, 0, 0, {}]])
  const output = add("output_softmax", "Activation", [embedding], { activation: "softmax" })
  layers.at(-1)!.inbound_nodes[0][0][1] = 1 // output of the 2nd call

  return {
    modelTopology: {
      class_name: "Functional",
      config: {
        name: config.name,
        layers,
        input_layers: [[input, 0, 0]],
        output_layers: [[output, 0, 0]],
      },
      keras_version: "tfjs-layers 4.22.0",
      backend: "tensor_flow.js",
    },
    format: "layers-model",
    generatedBy: "scripts/lfm-model-json.mts",
    convertedBy: null,
    weightsManifest: [{ paths: [], weights }], // only names and shapes
  }
}
