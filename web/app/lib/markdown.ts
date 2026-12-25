// The model's markdown -> a small tree of known tags, with the values it predicted
// marked. markdown-it only parses here (its HTML renderer is never called), so model
// text can reach the page as text nodes and the tags in MdTag, and nothing else.
//
// - Raw HTML stays text. A link is kept only for http(s); any other target leaves its
//   words. An image is its alt text: nothing is fetched on the model's say-so.
// - Headings are demoted to the card's scale: # and ## are h4, deeper ones h5.
// - A line break inside a paragraph stays a "\n" in the text (Markdown.vue shows it).
// - No words are lost: markdown-it drops the cells a row has past its head's columns, the
//   text on a fence's opening line, and whatever is nested past its limit. All are kept.
// - Predicted ranges are found on the joined words of a block, then the text nodes are
//   split at the range edges, so "**3.61**M" is marked as one number.

import MarkdownIt from "markdown-it";
import { predictedRanges } from "./highlight";
import type { Claim } from "./turns";

export type MdTag =
  | "p" | "strong" | "em" | "s" | "code" | "pre" | "ul" | "ol" | "li" | "h4" | "h5"
  | "table" | "thead" | "tbody" | "tr" | "th" | "td" | "a" | "blockquote" | "hr" | "br";
export type MdAlign = "left" | "right" | "center";
export type MdElement = { tag: MdTag; children: MdNode[]; href?: string; align?: MdAlign; start?: number };
export type MdText = { text: string; predicted: boolean };
export type MdNode = MdElement | MdText;

type Token = ReturnType<MarkdownIt["parse"]>[number];
type BlockRule = Parameters<MarkdownIt["block"]["ruler"]["at"]>[1];

const md = new MarkdownIt({ html: false, linkify: false, typographer: false })
  // lheading: while a list streams in, "Reasons:\n-" would flash as an underlined heading.
  // reference: "[note]: https://…" would vanish from the answer as a link definition.
  .disable(["lheading", "reference"]);
// Let every target parse as a link, so a refused one leaves its words and not its
// syntax; `open` below is the one place that decides which targets are kept.
md.validateLink = () => true;

// "5*3*2" is arithmetic: a run of asterisks with a digit directly on both sides is text.
md.inline.ruler.before("emphasis", "digit_asterisks", (state, silent) => {
  const { src, pos, posMax } = state;
  if (silent || src[pos] !== "*" || !/\d/.test(src[pos - 1] ?? "")) return false;
  let end = pos;
  while (end < posMax && src[end] === "*") end++;
  if (end >= posMax || !/\d/.test(src[end]!)) return false;
  state.pending += src.slice(pos, end);
  state.pos = end;
  return true;
});

// markdown-it's own table rule, then the cells it left out of a row join that row's last.
const parseTable: BlockRule = (() => {
  const only = new MarkdownIt();
  only.block.ruler.enableOnly("table");
  return only.block.ruler.getRules("")[0]!;
})();
/** A row's cells, split as markdown-it splits them: at every pipe not escaped with "\". */
function cellsOf(line: string): string[] {
  const cells = line.trim().split(/(?<!\\)\|/).map((c) => c.replaceAll("\\|", "|"));
  if (cells[0] === "") cells.shift();
  if (cells.at(-1) === "") cells.pop();
  return cells.map((c) => c.trim());
}
md.block.ruler.at(
  "table",
  (state, startLine, endLine, silent) => {
    const before = state.tokens.length;
    if (!parseTable(state, startLine, endLine, silent)) return false;
    if (silent) return true;
    let line = startLine;
    let shown = 0;
    let last: Token | null = null;
    for (const t of state.tokens.slice(before)) {
      if (t.type === "tr_open") {
        line = t.map![0];
        shown = 0;
      } else if (t.type === "inline") {
        shown++;
        last = t;
      } else if (t.type === "tr_close" && last) {
        const surplus = cellsOf(state.src.slice(state.bMarks[line]! + state.tShift[line]!, state.eMarks[line])).slice(shown);
        if (surplus.length) last.content = [last.content, ...surplus].join(" | ");
      }
    }
    return true;
  },
  { alt: ["paragraph", "reference"] },
);

// markdown-it skips blocks at level 100 (its `maxNesting`): what a quote or list item at
// this level holds is lost.
const TOO_DEEP = 99;
const LANGUAGE = /^[A-Za-z][\w+#.-]*$/;
const WEB_LINK = /^https?:\/\//i;
const SAME = new Set(["p", "strong", "em", "s", "ul", "li", "table", "thead", "tbody", "tr", "blockquote"]);

/** The element an opening token stands for, or null when only its content is kept. */
function open(t: Token): MdElement | null {
  if (t.hidden) return null; // the paragraph of a tight list item
  if (t.type === "heading_open") return { tag: t.tag === "h1" || t.tag === "h2" ? "h4" : "h5", children: [] };
  if (t.type === "link_open") {
    const href = t.attrGet("href") ?? "";
    return WEB_LINK.test(href) ? { tag: "a", children: [], href } : null;
  }
  if (t.tag === "ol") {
    const start = Number(t.attrGet("start") ?? 1);
    return start === 1 ? { tag: "ol", children: [] } : { tag: "ol", children: [], start };
  }
  if (t.tag === "th" || t.tag === "td") {
    const align = /text-align:(left|right|center)/.exec(t.attrGet("style") ?? "")?.[1] as MdAlign | undefined;
    return align ? { tag: t.tag, children: [], align } : { tag: t.tag, children: [] };
  }
  return SAME.has(t.tag) ? { tag: t.tag as MdTag, children: [] } : null;
}

/** Nests a flat token list; `leaf` turns a token that opens and closes nothing into nodes. */
function nest(tokens: Token[], leaf: (t: Token) => MdNode[]): MdNode[] {
  const root: MdNode[] = [];
  const stack = [root];
  for (const t of tokens) {
    const into = stack[stack.length - 1]!;
    if (t.nesting === 1) {
      const node = open(t);
      if (node) into.push(node);
      stack.push(node ? node.children : into);
    } else if (t.nesting === -1) stack.pop();
    else for (const n of leaf(t)) into.push(n); // a spread overflows the stack on huge text
  }
  return root;
}

/** The words a reader sees for an inline token. */
function wordsOf(t: Token): string {
  if (t.type === "softbreak" || t.type === "hardbreak") return "\n";
  if (t.type === "image") return (t.children ?? []).map(wordsOf).join("");
  return t.content;
}

/** Cuts consecutive pieces of `text` into text nodes, split where a predicted range starts or ends. */
function marker(text: string, claims: Claim[]): (piece: string) => MdText[] {
  const ranges = predictedRanges(text, claims);
  let pos = 0;
  let r = 0;
  return (piece) => {
    const out: MdText[] = [];
    const end = pos + piece.length;
    while (pos < end) {
      while (r < ranges.length && ranges[r]![1] <= pos) r++;
      const range = ranges[r];
      const predicted = range !== undefined && range[0] <= pos;
      const stop = Math.min(end, range === undefined ? end : predicted ? range[1] : range[0]);
      out.push({ text: piece.slice(piece.length - (end - pos), piece.length - (end - stop)), predicted });
      pos = stop;
    }
    return out;
  };
}

function inline(tokens: Token[], claims: Claim[]): MdNode[] {
  const split = marker(tokens.map((t) => (t.nesting === 0 ? wordsOf(t) : "")).join(""), claims);
  return nest(tokens, (t) => {
    const text = split(wordsOf(t));
    if (t.type === "hardbreak") return [{ tag: "br", children: [] }];
    return t.type === "code_inline" ? [{ tag: "code", children: text }] : text;
  });
}

/** A code block's text. A fence's opening line is part of it unless it names a language. */
function codeOf(t: Token): string {
  const info = t.info.trim();
  const body = t.content.replace(/\n$/, "");
  if (!info || LANGUAGE.test(info)) return body;
  return body ? `${info}\n${body}` : info;
}

export function renderMarkdown(text: string, claims: Claim[]): MdNode[] {
  const tokens = md.parse(text, {});
  if (tokens.some((t) => t.level >= TOO_DEEP && (t.type === "blockquote_open" || t.type === "list_item_open")))
    return [{ tag: "p", children: marker(text, claims)(text) }];
  return nest(tokens, (t) => {
    if (t.type === "inline") return inline(t.children ?? [], claims);
    if (t.type === "hr") return [{ tag: "hr", children: [] }];
    // What is left are code blocks: quoted code, not a statement, so nothing is marked.
    return [{ tag: "pre", children: [{ tag: "code", children: [{ text: codeOf(t), predicted: false }] }] }];
  });
}

const textOf = (nodes: MdNode[]): string => nodes.map((n) => ("text" in n ? n.text : textOf(n.children))).join("");
/** The host a word names, if it looks like a web address ("bank.test/login", "https://…"). */
const ADDRESS = /^(?:[a-z][a-z\d+.-]*:\/\/)?((?:[\p{L}\p{N}-]+\.)+\p{L}{2,}|\d{1,3}(?:\.\d{1,3}){3})(?=[/:?#@]|$)/iu;

function hostname(url: string): string | null {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return null;
  }
}

/** Where a link really goes, when its own text looks like a different address; else null. */
export function hiddenHost(link: MdElement): string | null {
  const real = hostname(link.href ?? "");
  if (!real) return null;
  for (const word of textOf(link.children).replace(/\p{Cf}/gu, "").split(/\s+/)) {
    const claimed = ADDRESS.exec(word.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}/]+$/gu, ""))?.[1];
    if (claimed && hostname(`http://${claimed}`) !== real) return real;
  }
  return null;
}
