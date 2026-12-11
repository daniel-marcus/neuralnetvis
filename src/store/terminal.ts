import type { ReactNode } from "react"
import type { StateCreator } from "zustand"

export interface TerminalLine {
  id: number
  content: ReactNode
}

export interface TerminalSlice {
  terminal: {
    lines: TerminalLine[]
    history: string[] // executed commands, oldest first
    pendingRun?: { slug: string; startTime: number } // scene opened via "run" that is still loading
    fromTerminal: boolean // current scene was opened via "run" -> logo leads back to /terminal
    print: (...contents: ReactNode[]) => void
    clear: () => void
    addHistory: (cmd: string) => void
    update: (update: Partial<Omit<TerminalSlice["terminal"], "lines" | "history">>) => void
  }
}

let lineId = 0

export const createTerminalSlice: StateCreator<TerminalSlice> = (set) => ({
  terminal: {
    lines: [],
    history: [],
    pendingRun: undefined,
    fromTerminal: false,
    print: (...contents) =>
      set(({ terminal }) => ({
        terminal: {
          ...terminal,
          lines: [...terminal.lines, ...contents.map((content) => ({ id: lineId++, content }))],
        },
      })),
    clear: () => set(({ terminal }) => ({ terminal: { ...terminal, lines: [] } })),
    addHistory: (cmd) =>
      set(({ terminal }) => ({
        terminal: {
          ...terminal,
          history: terminal.history.at(-1) === cmd ? terminal.history : [...terminal.history, cmd],
        },
      })),
    update: (update) => set(({ terminal }) => ({ terminal: { ...terminal, ...update } })),
  },
})
