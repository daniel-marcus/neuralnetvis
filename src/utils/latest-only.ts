type Task = () => Promise<void>

/**
 * Runs at most one task at a time: requests in the meantime replace each other, only the latest one runs afterwards.
 * After an error, it continues with the next one.
 */
export function createLatestOnly(onError: (e: unknown) => void) {
  let isRunning = false
  let next: Task | undefined
  return async function request(task: Task) {
    next = task
    if (isRunning) return
    isRunning = true
    try {
      while (next) {
        const current: Task = next
        next = undefined
        await current().catch(onError)
      }
    } finally {
      isRunning = false
    }
  }
}
