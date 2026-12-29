import { afterEach, describe, expect, it, vi } from "vitest"
import * as tf from "@tensorflow/tfjs"
import { getModelDef } from "./models"
import { borrowModel, hasSharedModel, keepSharedModel, returnModel } from "./shared-model"
import type { LoadOptions } from "./load-pretrained"

const modelDef = getModelDef("lfm3-1.7b")!
const otherDef = getModelDef("lfm2.5-350m")!

function createLoader() {
  const loads: { options: LoadOptions; finish: () => tf.LayersModel; fail: () => void }[] = []
  const load = vi.fn(
    (_: unknown, options: LoadOptions = {}) =>
      new Promise<tf.LayersModel>((resolve, reject) => {
        options.signal?.addEventListener("abort", () => reject(options.signal!.reason))
        const finish = () => {
          const model = tf.sequential({ layers: [tf.layers.dense({ units: 1, inputShape: [1] })] })
          vi.spyOn(model, "dispose")
          resolve(model)
          return model
        }
        loads.push({ options, finish, fail: () => reject(new Error("offline")) })
      }),
  )
  return { load, loads }
}

describe("borrowModel", () => {
  afterEach(() => keepSharedModel())

  it("loads the model once and disposes it after the last user", async () => {
    const { load, loads } = createLoader()
    const both = [borrowModel(modelDef, {}, load), borrowModel(modelDef, {}, load)]
    const model = loads[0].finish()
    expect(await Promise.all(both)).toEqual([model, model])
    expect(await borrowModel(modelDef, {}, load)).toBe(model)
    expect(load).toHaveBeenCalledTimes(1)
    returnModel(model)
    returnModel(model)
    expect(model.dispose).not.toHaveBeenCalled()
    returnModel(model)
    expect(model.dispose).toHaveBeenCalledTimes(1)
    expect(hasSharedModel(modelDef)).toBe(false)
  })

  it("keeps an unused model until it's not needed anymore", async () => {
    const { load, loads } = createLoader()
    keepSharedModel(modelDef.key)
    const borrowed = borrowModel(modelDef, {}, load)
    const model = loads[0].finish()
    returnModel(await borrowed)
    expect(model.dispose).not.toHaveBeenCalled()
    expect(await borrowModel(modelDef, {}, load)).toBe(model)
    keepSharedModel()
    expect(model.dispose).not.toHaveBeenCalled()
    returnModel(model)
    expect(model.dispose).toHaveBeenCalledTimes(1)
  })

  it("keeps only one model", async () => {
    const { load, loads } = createLoader()
    keepSharedModel(modelDef.key)
    const both = [borrowModel(modelDef, {}, load), borrowModel(otherDef, {}, load)]
    const [model, other] = loads.map(({ finish }) => finish())
    for (const m of await Promise.all(both)) returnModel(m)
    expect(model.dispose).not.toHaveBeenCalled()
    expect(other.dispose).toHaveBeenCalledTimes(1)
    keepSharedModel(otherDef.key)
    expect(model.dispose).toHaveBeenCalledTimes(1)
  })

  it("cancels the download only if nobody else waits for it", async () => {
    const { load, loads } = createLoader()
    const [a, b] = [new AbortController(), new AbortController()]
    const first = borrowModel(modelDef, { signal: a.signal }, load)
    const second = borrowModel(modelDef, { signal: b.signal }, load)
    a.abort()
    await expect(first).rejects.toThrow()
    expect(loads[0].options.signal!.aborted).toBe(false)
    b.abort()
    await expect(second).rejects.toThrow()
    expect(loads[0].options.signal!.aborted).toBe(true)
    // starts over
    const third = borrowModel(modelDef, {}, load)
    expect(load).toHaveBeenCalledTimes(2)
    const model = loads[1].finish()
    returnModel(await third)
    expect(model.dispose).toHaveBeenCalledTimes(1)
  })

  it("shows the progress to everyone, also from the middle of the download", async () => {
    const { load, loads } = createLoader()
    const [first, second] = [vi.fn(), vi.fn()]
    const a = borrowModel(modelDef, { onProgress: first }, load)
    loads[0].options.onProgress!(1, 10)
    const b = borrowModel(modelDef, { onProgress: second }, load)
    expect(second).toHaveBeenLastCalledWith(1, 10)
    loads[0].options.onProgress!(5, 10)
    expect(first).toHaveBeenLastCalledWith(5, 10)
    expect(second).toHaveBeenLastCalledWith(5, 10)
    loads[0].finish()
    for (const model of await Promise.all([a, b])) returnModel(model)
  })

  it("can be tried again after an error", async () => {
    const { load, loads } = createLoader()
    const failed = borrowModel(modelDef, {}, load)
    loads[0].fail()
    await expect(failed).rejects.toThrow("offline")
    const borrowed = borrowModel(modelDef, {}, load)
    expect(load).toHaveBeenCalledTimes(2)
    loads[1].finish()
    returnModel(await borrowed)
  })
})
