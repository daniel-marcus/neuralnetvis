import { describe, expect, it } from "vitest"
import { TokenWindow } from "./token-window"

// applies the writes to an array, as SceneWriter to the buffers. 0: empty
function createSlots(size: number, isEmpty = true) {
  const window = new TokenWindow(size, isEmpty)
  const slots = Array<number>(size).fill(isEmpty ? 0 : -1)
  // values of the positions: branch + position
  const write = (start: number, count: number, branch = 100) => {
    const { parts, cleared, isContinued } = window.write(start, count)
    for (const { slot, count: n } of cleared) slots.fill(0, slot, slot + n)
    for (const { slot, offset, count: n } of parts)
      for (let i = 0; i < n; i++) slots[slot + i] = branch + start + offset + i
    return isContinued
  }
  // as shown: from the first position of the window on
  const read = () => slots.map((_, i) => slots[(window.startSlot + i) % size])
  return { window, write, read }
}

describe("TokenWindow", () => {
  it("fills up and then drops the oldest positions", () => {
    const { window, write, read } = createSlots(4)
    write(0, 3)
    expect(read()).toEqual([100, 101, 102, 0])
    write(3, 1)
    expect(read()).toEqual([100, 101, 102, 103])
    write(4, 1)
    expect(read()).toEqual([101, 102, 103, 104])
    write(5, 3) // over the end of the buffer
    expect(read()).toEqual([104, 105, 106, 107])
    expect([window.start, window.end]).toEqual([4, 8])
  })

  it("keeps only the last positions of a long text", () => {
    const { write, read } = createSlots(4)
    write(0, 10)
    expect(read()).toEqual([106, 107, 108, 109])
  })

  it("starts over with a new text", () => {
    const { write, read } = createSlots(4)
    write(0, 6)
    expect(write(0, 2, 200)).toBe(false)
    expect(read()).toEqual([200, 201, 0, 0])
  })

  it("starts over after a gap", () => {
    const { write, read } = createSlots(4)
    write(0, 3)
    expect(write(9, 2)).toBe(false)
    expect(read()).toEqual([109, 110, 0, 0])
    expect(write(11, 1)).toBe(true)
    expect(read()).toEqual([109, 110, 111, 0])
  })

  it("continues from an earlier position with the ones that are still there", () => {
    const { window, write, read } = createSlots(4)
    write(0, 6) // 2, 3, 4, 5
    expect(write(4, 1, 200)).toBe(true)
    expect(read()).toEqual([102, 103, 204, 0])
    write(5, 2, 200)
    expect(read()).toEqual([103, 204, 205, 206])
    // all earlier ones are overwritten
    expect(write(2, 1, 300)).toBe(false)
    expect(read()).toEqual([302, 0, 0, 0])
    expect(window.start).toBe(2)
  })

  it("clears unknown values with the first write", () => {
    const { write, read } = createSlots(4, false)
    write(0, 2)
    expect(read()).toEqual([100, 101, 0, 0])
  })
})
