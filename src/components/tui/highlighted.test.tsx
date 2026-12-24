import { renderToStaticMarkup } from "react-dom/server"
import { expect, test } from "vitest"
import { Highlighted } from "./highlighted"

const render = (text: string, offset?: number) =>
  renderToStaticMarkup(
    <Highlighted text={text} offset={offset} ranges={[{ start: 2, end: 4 }]} />,
  ).replace(' class="text-marker"', "")

test("highlights the ranges, also in a part of the text", () => {
  expect(render("a @b c")).toBe("a <span>@b</span> c")
  expect(render("a @")).toBe("a <span>@</span>")
  expect(render("b c", 3)).toBe("<span>b</span> c")
  expect(render(" c", 4)).toBe(" c")
})
