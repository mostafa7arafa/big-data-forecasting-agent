<script lang="ts">
// Model text, formatted: lib/markdown.ts parses it into a tree of known tags and this
// builds the elements, text as text nodes. Values the agent predicted are set in survey
// red, which prose uses for nothing else. Size, colour and measure come from the parent.
import { computed, defineComponent, h, type PropType, type VNodeChild } from "vue";
import TableScroll from "./TableScroll.vue";
import { hiddenHost, renderMarkdown, type MdElement, type MdNode } from "../../lib/markdown";
import type { Claim } from "../../lib/turns";

function link(node: MdElement): VNodeChild {
  const host = hiddenHost(node);
  return h("a", { href: node.href, target: "_blank", rel: "noopener noreferrer" }, [
    ...node.children.map(build),
    host && h("span", { class: "md__host" }, ` (${host})`),
    h("span", { class: "visually-hidden" }, " (opens in a new tab)"),
  ]);
}

function build(node: MdNode): VNodeChild {
  if ("text" in node) {
    return node.predicted ? h("em", { class: "predicted", "data-predicted": "" }, node.text) : node.text;
  }
  // Built inside the slot: TableScroll renders again on its own when it starts to scroll.
  if (node.tag === "table") return h(TableScroll, null, { default: () => h("table", node.children.map(build)) });
  if (node.tag === "a") return link(node);
  const children = node.children.map(build);
  switch (node.tag) {
    case "ol":
      return h("ol", { start: node.start }, children);
    case "th":
      return h("th", { scope: "col", "data-align": node.align }, children);
    case "td":
      return h("td", { "data-align": node.align }, children);
    default:
      return h(node.tag, children);
  }
}

export default defineComponent({
  name: "Markdown",
  props: {
    text: { type: String, required: true },
    claims: { type: Array as PropType<Claim[]>, default: () => [] },
  },
  setup(props) {
    const tree = computed(() => renderMarkdown(props.text, props.claims));
    return () => h("div", { class: "md" }, tree.value.map(build));
  },
});
</script>

<style scoped>
.md { display: flex; flex-direction: column; gap: 0.6em; min-width: 0; overflow-wrap: anywhere; text-wrap: pretty; }
/* Single line breaks in the text are kept. */
.md p, .md li, .md h4, .md h5 { white-space: pre-line; }
.predicted { color: var(--red); font-style: normal; font-weight: 600; }
.md strong { font-weight: 600; }
.md h4, .md h5 { margin: 0; font-size: 1em; font-weight: 600; text-wrap: balance; }
.md h5 { color: var(--ink-2); }
.md > * + h4, .md > * + h5 { margin-top: 0.5em; }
.md ul, .md ol { display: flex; flex-direction: column; gap: 0.25em; padding-left: 1.5em; }
.md ul { list-style: disc; }
.md ol { list-style: decimal; }
.md li::marker { color: var(--ink-2); }
.md li > ul, .md li > ol { margin-top: 0.25em; }
.md li > p + p { margin-top: 0.6em; }
.md blockquote { display: flex; flex-direction: column; gap: 0.6em; margin: 0; padding-left: 12px; border-left: var(--hair) solid var(--ink-2); color: var(--ink-2); }
.md hr { width: 100%; margin: 0.4em 0; border: 0; border-top: var(--hair) solid var(--rule); }
.md code { font: 0.875em/1.5 ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace; }
.md pre {
  margin: 0;
  padding: 10px 12px;
  border: var(--hair) solid var(--rule);
  border-radius: 6px;
  white-space: pre-wrap;
}
.md pre code { font-size: 12px; }
/* Holds its hidden note, which would otherwise be placed against the page and scroll it. */
.md a { position: relative; }
.md__host { color: var(--ink-2); }
/* Ruled as the chart frame is: ink on top, sheet rules under. */
.md table { border-collapse: collapse; border-top: var(--hair) solid var(--ink); font-size: 14px; line-height: 1.45; }
.md th, .md td {
  max-width: 36ch;
  padding: 5px 20px 5px 0;
  border-bottom: var(--hair) solid var(--rule);
  overflow-wrap: normal;
  text-align: left;
  vertical-align: baseline;
}
.md th:last-child, .md td:last-child { padding-right: 0; }
.md th { color: var(--ink-2); font-size: 12.5px; font-weight: 600; white-space: nowrap; }
.md [data-align="right"] { text-align: right; }
.md [data-align="center"] { text-align: center; }
/* On a phone a table scrolls instead of squeezing its words into a column of one. */
@media (max-width: 720px) {
  .md table { width: max-content; }
  .md th, .md td { max-width: 26ch; }
}
</style>
