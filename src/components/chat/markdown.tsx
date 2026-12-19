import { createContext, Fragment, memo, useContext, type ReactNode } from "react"
import { Marked, type MarkedToken, type Token, type Tokens } from "marked"
import { CodeBlock } from "./code-block"
import { Hint } from "./commands"
import { DownloadLink, isFile } from "./download-link"

// Markdown in the look of a terminal: one font size, gaps of whole lines. Rendered from the tokens of the
// parser, never as HTML: the text comes from a model

// no headings underlined with - or =: the start of a list would turn the line before into one while streaming
const parser = new Marked({ tokenizer: { lheading: () => undefined } })

// parsed again with each streamed token, but only blocks with new text are rendered
export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <div className="flex flex-col gap-[1lh]">
      {parser
        .lexer(text)
        .filter(isVisible)
        .map((token, i) => (
          <Block key={i} token={token} />
        ))}
    </div>
  )
})

// blank lines are gaps, link definitions are already resolved
const isVisible = ({ type }: Token) => type !== "space" && type !== "def"

const Block = memo(
  function Block({ token }: { token: Token }) {
    return <div className="min-w-0">{renderBlock(token as MarkedToken)}</div>
  },
  // a reference link changes without its raw text, as soon as its definition is streamed
  (a, b) => a.token.raw === b.token.raw && !a.token.raw.includes("["),
)

function renderBlock(token: MarkedToken): ReactNode {
  switch (token.type) {
    case "heading":
      return (
        <div role="heading" aria-level={token.depth} className="text-white font-bold">
          <Inline tokens={token.tokens} />
        </div>
      )
    case "code":
      return <CodeBlock code={token.text} lang={token.lang} />
    case "list":
      return <List list={token} />
    case "blockquote":
      return (
        <blockquote className="pl-[1ch] border-l border-muted flex flex-col gap-[1lh]">
          <Blocks tokens={token.tokens} />
        </blockquote>
      )
    case "table":
      return <Table table={token} />
    case "hr":
      return <hr className="my-[0.5lh] border-menu-border" />
    case "html":
      return token.raw.trimEnd()
    case "paragraph":
      return <Inline tokens={token.tokens} />
    default:
      return <Inline tokens={[token]} />
  }
}

const Blocks = ({ tokens }: { tokens: Token[] }) =>
  tokens.filter(isVisible).map((token, i) => <Block key={i} token={token} />)

function List({ list }: { list: Tokens.List }) {
  const Tag = list.ordered ? "ol" : "ul"
  const start = Number(list.start)
  const markerWidth = list.ordered ? `${start + list.items.length - 1}.`.length : 1
  return (
    <Tag className={`flex flex-col ${list.loose ? "gap-[1lh]" : ""}`}>
      {list.items.map((item, i) => (
        <li key={i} className="flex gap-[1ch]">
          <span className="text-marker shrink-0 text-right" style={{ width: `${markerWidth}ch` }}>
            {list.ordered ? `${start + i}.` : "-"}
          </span>
          {item.task && <span className="shrink-0">{item.checked ? "[x]" : "[ ]"}</span>}
          <div className={`min-w-0 flex flex-col ${list.loose ? "gap-[1lh]" : ""}`}>
            <Blocks tokens={item.tokens.filter((t) => t.type !== "checkbox")} />
          </div>
        </li>
      ))}
    </Tag>
  )
}

const ALIGN = { left: "text-left", center: "text-center", right: "text-right" }

const getCellClass = ({ align }: Tokens.TableCell) =>
  `px-[1ch] border border-menu-border align-top ${ALIGN[align ?? "left"]}`

function Table({ table: { header, rows } }: { table: Tokens.Table }) {
  return (
    <div className="overflow-x-auto">
      <table className="border-collapse wrap-normal">
        <thead>
          <tr>
            {header.map((cell, i) => (
              <th key={i} className={`text-white font-bold ${getCellClass(cell)}`}>
                <Inline tokens={cell.tokens} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j} className={getCellClass(cell)}>
                  <Inline tokens={cell.tokens} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const Inline = ({ tokens }: { tokens: Token[] }) =>
  tokens.map((token, i) => <Fragment key={i}>{renderInline(token as MarkedToken)}</Fragment>)

function renderInline(token: MarkedToken): ReactNode {
  switch (token.type) {
    case "strong":
      return (
        <strong className="text-white">
          <Inline tokens={token.tokens} />
        </strong>
      )
    case "em":
      return (
        <em>
          <Inline tokens={token.tokens} />
        </em>
      )
    case "del":
      return (
        <del>
          <Inline tokens={token.tokens} />
        </del>
      )
    case "codespan":
      return <InlineCode text={token.text} />
    case "br":
      return <br />
    case "link":
      return (
        <Link href={token.href}>
          <Inline tokens={token.tokens} />
        </Link>
      )
    case "image": // not loaded: the address could be anything
      return <Link href={token.href}>{token.text || token.href}</Link>
    case "escape":
      return token.text
    case "html":
      return /^<br\s*\/?>$/i.test(token.raw) ? <br /> : token.raw
    case "text":
      return token.tokens ? <Inline tokens={token.tokens} /> : decodeEntities(token.text)
    default:
      return token.raw
  }
}

const IsInLink = createContext(false)

// models often mention their files as code instead of a link
function InlineCode({ text }: { text: string }) {
  const isInLink = useContext(IsInLink)
  const code = <code className="text-marker/80">{text}</code>
  return !isInLink && isFile(text) ? <DownloadLink path={text}>{code}</DownloadLink> : code
}

// to web pages and files of the model. Other links are shown, but can't be clicked
function Link({ href, children }: { href: string; children: ReactNode }) {
  const content = <IsInLink value={true}>{children}</IsInLink>
  if (/^https?:\/\//i.test(href)) {
    return (
      <a href={href} target="_blank" rel="noopener noreferrer" className="underline">
        {content}
      </a>
    )
  }
  const path = decodePath(href)
  if (isFile(path)) return <DownloadLink path={path}>{content}</DownloadLink>
  return (
    <>
      {children} <Hint>({href})</Hint>
    </>
  )
}

// the parser encodes the targets of links, e.g. spaces
function decodePath(href: string) {
  try {
    return decodeURIComponent(href)
  } catch {
    return href // "%" in the name
  }
}

const ENTITIES: Record<string, string> = {
  "&amp;": "&",
  "&lt;": "<",
  "&gt;": ">",
  "&quot;": '"',
  "&#39;": "'",
  "&nbsp;": "\u00a0",
}

// the parser leaves them to the browser
const decodeEntities = (text: string) =>
  text.replace(/&(?:amp|lt|gt|quot|#39|nbsp);/g, (entity) => ENTITIES[entity])
