import { afterEach, expect, it, vi } from "vitest"
import { fetchJson } from "./fetch-json"

const API_URL = "https://api.test/search"
const options = { service: "api.test", query: "a" }

afterEach(() => vi.unstubAllGlobals())

const stubFetch = (fetchMock: typeof fetch) => vi.stubGlobal("fetch", vi.fn(fetchMock))

it("sends the parameters and returns the JSON", async () => {
  stubFetch(async () => Response.json({ a: 1 }))
  expect(await fetchJson(API_URL, { q: "a b&c", n: 2 }, options)).toEqual({ a: 1 })
  expect(vi.mocked(fetch).mock.calls[0][0]).toBe(`${API_URL}?q=a+b%26c&n=2`)
})

it("throws readable errors", async () => {
  stubFetch(async () => new Response("", { status: 429 }))
  await expect(fetchJson(API_URL, {}, options)).rejects.toThrow("api.test answered with status 429")
  stubFetch(async () => new Response("<html>"))
  await expect(fetchJson(API_URL, {}, options)).rejects.toThrow("api.test sent an invalid answer")
  stubFetch(async () => {
    throw new TypeError("Failed to fetch")
  })
  await expect(fetchJson(API_URL, {}, options)).rejects.toThrow("can't connect to api.test")
})

// rejects as soon as the signal is aborted
const hangingFetch: typeof fetch = (_url, init) =>
  new Promise((_resolve, reject) => {
    const signal = init!.signal!
    const onAbort = () => reject(signal.reason)
    if (signal.aborted) onAbort()
    else signal.addEventListener("abort", onAbort)
  })

it("can be interrupted", async () => {
  stubFetch(hangingFetch)
  const controller = new AbortController()
  const promise = fetchJson(API_URL, {}, { ...options, signal: controller.signal })
  controller.abort()
  await expect(promise).rejects.toThrow("interrupted")
})

it("stops after a timeout", async () => {
  stubFetch(hangingFetch)
  const timeout = new AbortController()
  const spy = vi.spyOn(AbortSignal, "timeout").mockReturnValue(timeout.signal)
  const promise = fetchJson(API_URL, {}, { ...options, signal: new AbortController().signal })
  timeout.abort(new DOMException("timed out", "TimeoutError"))
  await expect(promise).rejects.toThrow("api.test took too long to answer")
  spy.mockRestore()
})
