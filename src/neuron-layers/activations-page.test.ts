import { describe, expect, it } from "vitest"
import { ActivationsPage } from "./activations-page"
import { getChannelValues, getLayerValues } from "./layers"

describe("ActivationsPage", () => {
  it("gives three.js an array with the right size, but keeps it only if the values are used", () => {
    const page = new ActivationsPage(12, "test", "activations")
    const { attribute } = page
    expect(attribute.count).toBe(12)
    expect(attribute.array).toHaveLength(12)
    expect(attribute.array).not.toBe(attribute.array)
    page.getValues()[3] = 5
    expect(attribute.array[3]).toBe(5)
    expect(attribute.array).toBe(page.getValues())
  })

  it("layers and their color channels are views on the same values", () => {
    const page = new ActivationsPage(12, "test", "activations")
    const layer = { page, bufferOffset: 3, numNeurons: 6 }
    getLayerValues(layer).set([1, 2, 3, 4, 5, 6])
    expect([...page.getValues()]).toEqual([0, 0, 0, 1, 2, 3, 4, 5, 6, 0, 0, 0])
    expect([...getChannelValues(layer, 1, 3)]).toEqual([3, 4])
    expect([...getChannelValues(layer, 0, 1)]).toEqual([1, 2, 3, 4, 5, 6])
  })
})
