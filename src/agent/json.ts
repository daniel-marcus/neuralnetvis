// as Python's json.dumps: spaces after commas and colons, which gives other tokens than JSON.stringify.
// For everything that the model reads (chat templates are rendered in Python for the training)
export function toPythonJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(toPythonJson).join(", ")}]`
  if (value && typeof value === "object") {
    const entries = Object.entries(value).filter(([, v]) => v !== undefined)
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}: ${toPythonJson(v)}`).join(", ")}}`
  }
  return JSON.stringify(value) ?? "null"
}
