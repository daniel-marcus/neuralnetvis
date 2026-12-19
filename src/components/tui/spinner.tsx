import { useEffect, useState } from "react"

const SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

export const Spinner = ({ frame }: { frame: number }) => (
  <span className="text-marker">{SPINNER[frame % SPINNER.length]}</span>
)

// counts up while running, for text animations
export function useFrame(isRunning: boolean, interval = 80) {
  const [frame, setFrame] = useState(0)
  useEffect(() => {
    if (!isRunning) return
    const id = setInterval(() => setFrame((f) => f + 1), interval)
    return () => clearInterval(id)
  }, [isRunning, interval])
  return frame
}
