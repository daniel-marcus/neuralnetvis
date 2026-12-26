import { checkNetworkAccess } from "../permissions"

const TIMEOUT = 10_000 // ms

interface FetchOptions {
  service: string // see checkNetworkAccess
  query: string // shown to the user, if they have to allow the request
  signal?: AbortSignal
}

// GET request to a public API. All requests of tools have to go through it: it asks the user first, if necessary. Throws short errors, as the model reads them
export async function fetchJson<T>(
  url: string,
  params: Record<string, string | number>,
  { service, query, signal }: FetchOptions,
): Promise<T> {
  const { host } = new URL(url)
  const search = new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]))
  await checkNetworkAccess({ host, service, query }, signal)
  const timeout = AbortSignal.timeout(TIMEOUT)
  let res: Response
  try {
    res = await fetch(`${url}?${search}`, {
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
    if (res.ok) return (await res.json()) as T
  } catch (e) {
    throw new Error(getRequestError(e, host, signal), { cause: e })
  }
  throw new Error(`${host} answered with status ${res.status}`)
}

function getRequestError(e: unknown, host: string, signal?: AbortSignal) {
  if (signal?.aborted) return "interrupted"
  const name = e instanceof Error ? e.name : undefined
  if (name === "TimeoutError") return `${host} took too long to answer`
  if (name === "SyntaxError") return `${host} sent an invalid answer`
  return `can't connect to ${host}`
}
