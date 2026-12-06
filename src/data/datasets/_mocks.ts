import { mnist } from "./mnist"
import { loadAndSaveDsData } from "@/data/dataset"
import type { Dataset } from "@/data/types"

export const dsMnistMock: Dataset = {
  ...mnist,
  loaded: "full",
  storeBatchSize: 100,
  train: {
    index: "train",
    totalSamples: 20000,
  },
  test: {
    index: "test",
    totalSamples: 2000,
  },
}

// dsMnistMock reads its samples from IndexedDB: load them in a beforeAll
export const loadMnistMock = () => loadAndSaveDsData(mnist)
