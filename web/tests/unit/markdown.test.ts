// @vitest-environment happy-dom
// Formatted answers (Plan W3a Task 1): the model's markdown becomes a small tree of
// known tags, then Vue elements. Nothing it writes becomes HTML, links are http(s)
// only, and the values it predicted stay red inside the formatting.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { mount, type VueWrapper } from "@vue/test-utils";
import { nextTick } from "vue";
import { afterEach, describe, expect, it, vi } from "vitest";
import Markdown from "../../app/components/chat/Markdown.vue";
import { renderMarkdown, type MdNode } from "../../app/lib/markdown";
import type { Claim } from "../../app/lib/turns";
import { WEB } from "./helpers/fixtures";

const forecast = (...values: number[]): Claim => ({ text: "", type: "forecast", values, handles: [], fact_ids: [] });
const show = (text: string, claims: Claim[] = []) => mount(Markdown, { props: { text, claims } });
/** The text of each red mark, in order; a number split by formatting gives one per part. */
const red = (text: string, claims: Claim[]) => show(text, claims).findAll("[data-predicted]").map((m) => m.element.textContent);
const words = (nodes: MdNode[]): string => nodes.map((n) => ("text" in n ? n.text : words(n.children))).join("");

const HOSTILE: [input: string, visible: string][] = [
  ["<script>window.x=1</script>", "<script>window.x=1</script>"],
  ['<img src=x onerror="window.x=1">', '<img src=x onerror="window.x=1">'],
  ["[click](javascript:alert(1))", "click"],
  ["[click](data:text/html,<script>1</script>)", "click"],
  ["![pic](https://x.test/track.png)", "pic"],
  ["[a](//x.test)", "a"],
  ["<https://ok.test/?q=<script>>", "https://ok.test/?q=<script>"],
  // Beyond the plan's list.
  ["para\n\n<div onclick=\"window.x=1\">\nblock\n</div>", '<div onclick="window.x=1">'],
  ["[click](JaVaScRiPt:alert(1))", "click"],
  ["[click](&#106;avascript:alert(1))", "click"],
  ["[mail](mailto:a@x.test) and [local](/feedback)", "mail and local"],
  ["| a |\n|---|\n| <img src=x onerror=1> |", "<img src=x onerror=1>"],
  ["```\n<script>window.x=1</script>\n```", "<script>window.x=1</script>"],
];

describe("model text never becomes HTML", () => {
  it.each(HOSTILE)("%s is inert and still readable", (input, visible) => {
    const w = show(input);
    expect(w.find("script, img, iframe, div[onclick]").exists()).toBe(false);
    for (const a of w.findAll("a")) expect(a.attributes("href")).toMatch(/^https?:\/\//);
    for (const el of w.element.querySelectorAll("*"))
      expect(el.getAttributeNames().filter((n) => n.startsWith("on"))).toEqual([]);
    expect(w.text()).toContain(visible);
  });

  it("no component in web/app writes raw HTML", () => {
    const files = readdirSync(join(WEB, "app"), { recursive: true, encoding: "utf8" }).filter((f) => /\.(vue|ts)$/.test(f));
    expect(files.length).toBeGreaterThan(0);
    expect(files.filter((f) => /v-html|innerHTML/.test(readFileSync(join(WEB, "app", f), "utf8")))).toEqual([]);
  });
});

describe("formatting", () => {
  it("bold, italics, strikethrough and inline code", () => {
    const w = show("a **bold** and *it* and ~~old~~ and `code`");
    expect(w.get("strong").text()).toBe("bold");
    expect(w.get("em").text()).toBe("it");
    expect(w.get("s").text()).toBe("old");
    expect(w.get("code").text()).toBe("code");
    expect(w.text()).toBe("a bold and it and old and code");
  });

  it("paragraphs, with single line breaks kept", () => {
    const w = show("one\ntwo\n\nthree");
    expect(w.findAll("p").map((p) => p.element.textContent)).toEqual(["one\ntwo", "three"]);
  });

  it("nested lists, without a paragraph inside each tight item", () => {
    const w = show("- one\n  - inner\n- two");
    expect(w.findAll("ul")).toHaveLength(2);
    expect(w.get("ul ul li").text()).toBe("inner");
    expect(w.find("li p").exists()).toBe(false);
  });

  it("an ordered list keeps its start", () => {
    expect(show("3. c\n4. d").get("ol").attributes("start")).toBe("3");
    expect(show("1. a").get("ol").attributes("start")).toBeUndefined();
  });

  it("a quote, a rule and a code block", () => {
    const w = show("> said\n\n---\n\n```sql\nSELECT 1\n```");
    expect(w.get("blockquote p").text()).toBe("said");
    expect(w.find("hr").exists()).toBe(true);
    expect(w.get("pre code").element.textContent).toBe("SELECT 1");
  });

  it("headings are demoted to the card's scale", () => {
    const w = show("# One\n\n## Two\n\n### Three\n\n###### Six");
    expect(w.findAll("h4").map((h) => h.text())).toEqual(["One", "Two"]);
    expect(w.findAll("h5").map((h) => h.text())).toEqual(["Three", "Six"]);
    expect(w.find("h1, h2, h3, h6").exists()).toBe(false);
  });

  it("a pipe table has a head, a body and column alignment, in a wrapper that scrolls", () => {
    const w = show("| Name | Count | Mid |\n|:---|---:|:---:|\n| A | 12 | x |\n| B | 7 | y |");
    const wrap = w.get(".md__scroll");
    expect(wrap.element.firstElementChild!.tagName).toBe("TABLE");
    expect(w.findAll("thead th").map((c) => c.attributes("data-align"))).toEqual(["left", "right", "center"]);
    expect(w.findAll("tbody tr")).toHaveLength(2);
    expect(w.findAll("tbody tr")[1]!.findAll("td").map((c) => c.attributes("data-align"))).toEqual(["left", "right", "center"]);
    const src = readFileSync(join(WEB, "app/components/chat/TableScroll.vue"), "utf8");
    expect(src).toMatch(/\.md__scroll\s*\{[^}]*overflow-x:\s*auto/);
  });

  it("a web link opens in a new tab without handing over the page", () => {
    const a = show("see [the **docs**](https://x.test/a?b=1)").get("a");
    expect(a.attributes()).toMatchObject({ href: "https://x.test/a?b=1", rel: "noopener noreferrer", target: "_blank" });
    expect(a.get("strong").text()).toBe("docs");
  });

  it("an image is its alt text, formatting included as words", () => {
    const w = show("before ![a *chart*](https://x.test/c.png) after");
    expect(w.text()).toBe("before a chart after");
  });

  it("text shaped like a link definition is not swallowed", () => {
    expect(show("[note]: https://x.test\n\nrest").text()).toContain("[note]:");
  });
});

const SAMPLE = `## Demand next month

Expect **3.61M** trips in *January*, likely between **3.42M and 3.80M** (80% range). See [the method](https://x.test/method).

| Area | Trips | Change |
|:-----|------:|:------:|
| North | 1.92M | +2.1% |
| South | 1.11M | -0.4% |

What moves it:

- The first week is **slow**
  - the holiday falls midweek
- The last week recovers

1. Check the \`month\` grain
2. Compare with last year

> Ranges come from the backtest, not from a guess about causes.

\`\`\`sql
SELECT month, total FROM monthly ORDER BY month
\`\`\`

One more line to end on, with ~~old~~ text and a *half-open **mark.`;

/** The letters and digits of a text, in order: what "no words lost" is checked on. */
const letters = (t: string) => t.replace(/[^\p{L}\p{N}]/gu, "");
/** The same for markdown source, minus what is meant to go: link targets, a fence's
 * language word, and list numbers (drawn as markers). */
const expected = (src: string) =>
  letters(
    src
      .replace(/^( *(?:```|~~~))[ \t]*[A-Za-z][\w+#.-]*[ \t]*$/gm, "$1")
      .replace(/\]\([^()\s]*\)/g, "]")
      .replace(/^ *\d+[.)](?=\s|$)/gm, ""),
  );

const SAMPLES: Record<string, string> = {
  answer: SAMPLE,
  "a row longer than the head": "| a | b |\n|---|---|\n| 1 | 2 | 3.61M kept | more |\n| 3 | 4 |\n\nafter",
  "code on the fence line": "Before\n\n```SELECT total 3.61M FROM x\n\nmore code\n```\n\nafter\n\n~~~ 3.61M and on",
  "deep quotes": `start\n\n${">".repeat(104)} deep 3.61M\n\nend`,
  "deep lists": `start\n\n${"- ".repeat(60)}deep 3.61M`,
  arithmetic: "so 5*3*2 and 2**3**4 and **3.61**M and *it*",
};

describe("half-arrived text", () => {
  it("the sample is long enough to mean something", () => expect(SAMPLE.length).toBeGreaterThanOrEqual(600));

  it.each(Object.entries(SAMPLES))("every prefix keeps every letter and digit: %s", (_name, sample) => {
    const lost: string[] = [];
    for (let i = 0; i <= sample.length; i++) {
      const cut = sample.slice(0, i);
      const got = letters(words(renderMarkdown(cut, [forecast(3_611_381.66)])));
      if (got !== expected(cut)) lost.push(`${i}: ${JSON.stringify(cut.slice(-40))}`);
    }
    expect(lost).toEqual([]);
  });

  it("every prefix of the sample mounts", () => {
    for (let i = 0; i <= SAMPLE.length; i++) expect(() => show(SAMPLE.slice(0, i)).unmount(), `prefix ${i}`).not.toThrow();
  });

  it("a list about to start does not turn the line above it into a heading", () => {
    for (const cut of ["What moves it:\n-", "What moves it:\n--", "What moves it:\n="])
      expect(show(cut).find("h1, h2, h3, h4, h5").exists(), JSON.stringify(cut)).toBe(false);
  });

  it("an open mark stays as text until it closes", () => {
    expect(show("about **3.61").text()).toBe("about **3.61");
  });
});

describe("predicted values inside formatting", () => {
  const claims = [forecast(3_611_381.66)];

  it("marks a bold number", () => {
    const w = show("Expect **3.61M** trips", claims);
    expect(w.get("strong [data-predicted]").text()).toBe("3.61M");
  });
  it("marks a number split by formatting as one number", () => {
    expect(red("Expect **3.61**M trips", claims)).toEqual(["3.61", "M"]);
    expect(red("Expect 3.61 **million** trips", claims).join("")).toBe("3.61 million");
  });
  it("marks a table cell, a list item, a heading, a link and inline code", () => {
    expect(red("| Month | Trips |\n|---|---|\n| Jan | 3.61M |", claims)).toEqual(["3.61M"]);
    expect(red("- 3.61M trips", claims)).toEqual(["3.61M"]);
    expect(red("## 3.61M trips", claims)).toEqual(["3.61M"]);
    expect(red("[3.61M](https://x.test)", claims)).toEqual(["3.61M"]);
    expect(red("`3.61M`", claims)).toEqual(["3.61M"]);
  });
  it("leaves a measured number in the same sentence in ink", () => {
    const measured: Claim = { ...forecast(3_840_000), type: "descriptive" };
    expect(red("Expect **3.61M**, down from **3.84M**.", [...claims, measured])).toEqual(["3.61M"]);
  });
  it("marks nothing in a code block, and nothing without claims", () => {
    expect(red("```\n3.61M\n```", claims)).toEqual([]);
    expect(red("Expect **3.61M**", [])).toEqual([]);
  });
  it("a range keeps its shared unit across formatting", () => {
    expect(red("**3.42**–**3.80M**", [forecast(3_420_390, 3_802_373)])).toEqual(["3.42", "3.80M"]);
  });
  it("loses no text when it splits at the edges of a mark", () => {
    expect(words(renderMarkdown("a **b 3.61**M c", claims))).toBe("a b 3.61M c");
  });
});

describe("cost", () => {
  it("a 3,000-character answer parses and highlights well inside a frame", () => {
    const long = SAMPLE.repeat(Math.ceil(3000 / SAMPLE.length)).slice(0, 3000);
    const claims = [forecast(3_611_381.66, 3_420_390, 3_802_373)];
    for (let i = 0; i < 20; i++) renderMarkdown(long, claims);
    const times = Array.from({ length: 41 }, () => {
      const t = performance.now();
      renderMarkdown(long, claims);
      return performance.now() - t;
    }).sort((a, b) => a - b);
    expect(times[20]).toBeLessThan(8);
  });
});

describe("no words are lost", () => {
  const claims = [forecast(3_611_381.66)];
  const cells = (w: VueWrapper) => w.findAll("tbody td").map((c) => c.text());
  const table = (row: string) => `| a | b |\n|---|---|\n${row}`;

  it("cells past the head's columns join the last one, predicted values still red", () => {
    const w = show(table("| 1 | 2 | 3.61M kept |"), claims);
    expect(cells(w)).toEqual(["1", "2 | 3.61M kept"]);
    expect(w.findAll("[data-predicted]").map((m) => m.text())).toEqual(["3.61M"]);
  });
  it("an escaped pipe is part of its cell; a pipe inside code splits it, words kept", () => {
    expect(cells(show(table("| 1 | x \\| y |")))).toEqual(["1", "x | y"]);
    expect(cells(show(table("| 1 | x \\| y | z |")))).toEqual(["1", "x | y | z"]);
    expect(cells(show(table("| 1 | `p | q` |")))).toEqual(["1", "p | q"]);
  });
  it("in a quote or a list, and only on the rows that are too long", () => {
    expect(cells(show("> | a | b |\n> |---|---|\n> | 1 | 2 | 3 |\n> | 4 | 5 |"))).toEqual(["1", "2 | 3", "4", "5"]);
    expect(cells(show("- | a | b |\n  |---|---|\n  | 1 | 2 | 3 |"))).toEqual(["1", "2 | 3"]);
  });

  it("text on a fence's opening line is code, a lone language word is not", () => {
    const code = (t: string) => show(t).get("pre code").element.textContent;
    expect(code("```SELECT total 3.61M")).toBe("SELECT total 3.61M");
    expect(code("~~~ 3.61M")).toBe("3.61M");
    expect(code("```sql title\nx\n```")).toBe("sql title\nx");
    expect(code("```sql\nx\n```")).toBe("x");
    expect(code("``` c++ \nx\n```")).toBe("x");
  });

  it("nesting past the parser's limit falls back to one plain paragraph", () => {
    const w = show(`${">".repeat(101)} deep 3.61M`, claims);
    expect(w.findAll("p")).toHaveLength(1);
    expect(w.find("blockquote").exists()).toBe(false);
    expect(w.text()).toContain("deep 3.61M");
    expect(w.get("[data-predicted]").text()).toBe("3.61M");
    expect(show(`${">".repeat(20)} fine`).find("blockquote").exists()).toBe(true);
  });

  it("a very long paragraph does not overflow the stack", () => {
    expect(words(renderMarkdown("a\n".repeat(200_000), [])).length).toBeGreaterThan(390_000);
  });

  it("an asterisk between digits is a multiplication sign", () => {
    const w = show("5*3*2 and 2**3**4 and 2 * 3 * 4");
    expect(w.text()).toBe("5*3*2 and 2**3**4 and 2 * 3 * 4");
    expect(w.find("em, strong").exists()).toBe(false);
    const split = show("**3.61**M", claims);
    expect(split.get("strong").text()).toBe("3.61");
    expect(split.text()).toBe("3.61M");
  });
});

describe("tables and links for assistive tech", () => {
  const TABLE = "| a |\n|---|\n| 1 |";
  const widths = (scroll: number, client: number) => {
    const owner = (k: string) => (Object.hasOwn(HTMLElement.prototype, k) ? HTMLElement : Element).prototype;
    vi.spyOn(owner("scrollWidth"), "scrollWidth", "get").mockReturnValue(scroll);
    vi.spyOn(owner("clientWidth"), "clientWidth", "get").mockReturnValue(client);
  };
  afterEach(() => void vi.restoreAllMocks());

  it("a table that fits is not a tab stop or a group", async () => {
    widths(300, 300);
    const box = show(TABLE).get(".md__scroll");
    await nextTick();
    for (const a of ["tabindex", "role", "aria-label"]) expect(box.attributes(a), a).toBeUndefined();
  });
  it("a table that overflows is a named group in the tab order, never a landmark", async () => {
    widths(600, 300);
    const w = show(TABLE);
    await nextTick();
    expect(w.get(".md__scroll").attributes()).toMatchObject({ tabindex: "0", role: "group", "aria-label": "Table" });
    // It stops being one when it fits again, here after its text changed.
    vi.restoreAllMocks();
    widths(300, 300);
    await w.setProps({ text: `${TABLE}\n| 2 |` });
    await nextTick();
    expect(w.get(".md__scroll").attributes("tabindex")).toBeUndefined();
    expect(w.findAll("tbody tr")).toHaveLength(2);
  });

  it("a link says it opens in a new tab, for screen readers only", () => {
    const a = show("[docs](https://x.test)").get("a");
    expect(a.get(".visually-hidden").text()).toBe("(opens in a new tab)");
    expect(a.find(".md__host").exists()).toBe(false);
  });

  const host = (t: string) => {
    const el = show(t).find("a .md__host");
    return el.exists() ? el.text() : null;
  };
  it("shows the host when the link text looks like a different address", () => {
    expect(host("[https://bank.test](https://evil.test/a)")).toBe("(evil.test)");
    expect(host("[see bank.test/login, now](https://evil.test)")).toBe("(evil.test)");
    expect(host("[**bank**.test](https://evil.test)")).toBe("(evil.test)");
    expect(host("[https://bank.test@evil.test](https://bank.test@evil.test/)")).toBe("(evil.test)");
    expect(host("[bank.test](https://bank.test.evil.test)")).toBe("(bank.test.evil.test)");
  });
  it("adds nothing when the text is the same address or no address", () => {
    expect(host("[https://x.test/a](https://x.test/a)")).toBeNull();
    expect(host("[www.x.test](https://x.test)")).toBeNull();
    expect(host("<https://x.test/a>")).toBeNull();
    expect(host("[about 3.61M, e.g. this](https://x.test)")).toBeNull();
  });
});
