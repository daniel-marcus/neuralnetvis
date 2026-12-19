import { chatMetadata } from "../metadata"

export async function generateMetadata() {
  return chatMetadata
}

// the chat itself is rendered in App, as the terminal
export default async function Page() {
  return null
}
