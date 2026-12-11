import { terminalMetadata } from "../metadata"

export async function generateMetadata() {
  return terminalMetadata
}

// the terminal itself is rendered in App, so that it can stay on top while a scene is loading
export default async function Page() {
  return null
}
