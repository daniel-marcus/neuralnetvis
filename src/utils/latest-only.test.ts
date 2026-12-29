import { describe, it, expect, vi } from "vitest"
import { createLatestOnly } from "./latest-only"

describe("createLatestOnly", () => {
  // tasks that run until they are finished from outside
  function setup() {
    const started: string[] = []
    const running = new Map<string, PromiseWithResolvers<void>>()
    const onError = vi.fn()
    const request = createLatestOnly(onError)
    const add = (name: string) =>
      request(() => {
        started.push(name)
        const task = Promise.withResolvers<void>()
        running.set(name, task)
        return task.promise
      })
    return { add, started, running, onError }
  }

  it("runs a single task right away", () => {
    const { add, started } = setup()
    void add("a")
    expect(started).toEqual(["a"])
  })

  it("runs only the latest of the tasks that were requested in the meantime", async () => {
    const { add, started, running } = setup()
    const done = add("a")
    void add("b")
    void add("c")
    expect(started).toEqual(["a"])
    running.get("a")!.resolve()
    await vi.waitFor(() => expect(started).toEqual(["a", "c"]))
    running.get("c")!.resolve()
    await done
    expect(started).toEqual(["a", "c"])
  })

  it("accepts new tasks after all are finished", async () => {
    const { add, started, running } = setup()
    const done = add("a")
    running.get("a")!.resolve()
    await done
    void add("b")
    expect(started).toEqual(["a", "b"])
  })

  it("continues after an error", async () => {
    const { add, started, running, onError } = setup()
    const error = new Error("failed")
    void add("a")
    void add("b")
    running.get("a")!.reject(error)
    await vi.waitFor(() => expect(started).toEqual(["a", "b"]))
    expect(onError).toHaveBeenCalledExactlyOnceWith(error)
  })
})
