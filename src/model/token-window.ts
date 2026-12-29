export interface WindowPart {
  slot: number // the first slot
  offset: number // the first of the new positions that is written there
  count: number
}

export interface SlotRange {
  slot: number
  count: number
}

/**
 * The last positions of a growing text in a buffer with a fixed number of slots (ring buffer): each new position
 * overwrites the oldest one. Only the bookkeeping, see SceneWriter for the buffers.
 * The window can be shorter than the text so far, even if there are free slots: after a gap (positions that were not
 * written) it starts over, and when the text continues from an earlier position, the ones that were already
 * overwritten are missing
 */
export class TokenWindow {
  start = 0 // the first position in the window
  end = 0 // after the last one
  private isUsed: boolean[] // slots that may not be zero

  // isEmpty: all slots are zero, otherwise they can have any values (they are cleared with the first write)
  constructor(
    readonly size: number,
    isEmpty = false,
  ) {
    this.isUsed = Array<boolean>(size).fill(!isEmpty)
  }

  // the slot of the first position
  get startSlot() {
    return this.start % this.size
  }

  // The new positions from start on replace all later ones. isContinued: the window still has earlier positions
  write(start: number, count: number) {
    const isContinued = start > this.start && start <= this.end
    this.end = start + count
    this.start = Math.max(isContinued ? this.start : start, this.end - this.size)

    const first = Math.max(start, this.end - this.size) // more new positions than slots: only the last ones
    const parts: WindowPart[] = []
    for (let position = first; position < this.end;) {
      const slot = position % this.size
      const numWritten = Math.min(this.end - position, this.size - slot)
      parts.push({ slot, offset: position - start, count: numWritten })
      position += numWritten
    }

    const cleared: SlotRange[] = []
    const length = this.end - this.start
    for (let slot = 0; slot < this.size; slot++) {
      const isInWindow = (slot - this.startSlot + this.size) % this.size < length
      if (this.isUsed[slot] && !isInWindow) {
        const last = cleared.at(-1)
        if (last && last.slot + last.count === slot) last.count++
        else cleared.push({ slot, count: 1 })
      }
      this.isUsed[slot] = isInWindow
    }
    return { parts, cleared, isContinued }
  }
}
