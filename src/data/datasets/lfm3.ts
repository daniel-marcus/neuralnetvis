import { getModelDef } from "@/model/models"
import type { DatasetDef } from "@/data/types"

export const lfm3: DatasetDef = {
  key: "lfm3",
  name: "LFM3",
  isModelDs: true,
  task: "nextToken",
  description: "Chat with a language model (pretrained LFM3-1.7B)",
  version: new Date("2026-12-20"),
  aboutUrl: "https://huggingface.co/LiquidAI/LFM3-1.7B",
  // the conversation in the chat template (see Lfm3ChatTokenizer) + padding (<|pad|>), cut off after 256 tokens
  // no samples: only the model, input via the sample viewer
  inputDims: [256],
  outputLabels: [], // vocabulary from the tokenizer, it's loaded with the weights, see loadTokenizer in dataset.ts
  tokenizerName: "Lfm3ChatTokenizer",
  temperature: 0.1, // recommended in generation_config.json, at 0.8 it makes up more facts
  model: getModelDef("lfm3-1.7b"),
  sampleViewer: true,
  drawOptions: {
    title: "Chat",
  },
}
