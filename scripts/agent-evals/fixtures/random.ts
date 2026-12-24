// Seeded randomness for the fixtures (mulberry32)
export function createRandom(seed: number) {
  let state = Math.imul(seed + 1, 0x9e3779b1)
  const next = () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), state | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const int = (min: number, max: number) => min + Math.floor(next() * (max - min + 1)) // inclusive
  const pick = <T>(items: readonly T[]) => items[int(0, items.length - 1)]
  return { int, pick }
}

export type Random = ReturnType<typeof createRandom>

export const range = (length: number) => Array.from({ length }, (_, i) => i)
