/** Undefined if it isn't UTF-8 text */
export function decodeText(buffer: ArrayBuffer | Uint8Array) {
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(buffer)
    // only \n, as the model writes it: edit_file needs exact matches
    return text.includes("\0") ? undefined : text.replace(/\r\n?/g, "\n")
  } catch {
    return undefined
  }
}
