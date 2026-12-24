import { beforeEach, describe, expect, test } from "vitest"
import { files } from "@/agent/files"
import { getMentionMenu } from "./mention-menu"

const getPaths = (input: string, caret = input.length) =>
  getMentionMenu(input, caret)?.options.map((o) => o.value)

beforeEach(() => {
  files.clear() // shared by all test files
  for (const path of ["data.csv", "dir/dates.txt", "my-data.csv", "with space.txt"]) {
    files.write(path, "x")
  }
})

describe("getMentionMenu", () => {
  test("shows all mentionable files after an @", () => {
    expect(getPaths("@")).toEqual(["data.csv", "dir/dates.txt", "my-data.csv"])
  })

  test("prefers matches at the start of the name", () => {
    expect(getPaths("sum of @DA")).toEqual(["data.csv", "dir/dates.txt", "my-data.csv"])
    expect(getPaths("@my")).toEqual(["my-data.csv"])
    files.write("a-data.csv", "x")
    expect(getPaths("@da")).toEqual(["data.csv", "dir/dates.txt", "a-data.csv", "my-data.csv"])
  })

  test("only completes the word at the caret", () => {
    expect(getPaths("@da please")).toBeUndefined()
    expect(getMentionMenu("see @data please", 7)).toMatchObject({ range: { start: 4, end: 9 } })
    expect(getPaths("see @da", 4)).toBeUndefined() // before the @
  })

  test("is closed if there is nothing to complete", () => {
    for (const input of ["", "da", "@nope", "@data.csv", "me@da", "/system @da"]) {
      expect(getPaths(input)).toBeUndefined()
    }
  })
})
