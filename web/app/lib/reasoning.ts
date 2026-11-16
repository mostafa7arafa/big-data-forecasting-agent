// Reasoning summaries arrive as markdown (OpenAI's summaries open each part with a
// "**Title**" line). The trace panel renders them as text nodes only, never as HTML:
// a bold line becomes a title, other inline markdown is stripped to its words.

export type ReasoningPart = { title: boolean; text: string };

const TITLE = /^\*\*(.+)\*\*$/;

/** The words of a line of inline markdown, with the marks removed. Plain text out. */
export function stripInline(s: string): string {
  return s
    .replace(/^#{1,6}\s+/, "") // a heading mark
    .replace(/!?\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)/g, "$1") // links and images: their text
    .replace(/`([^`]*)`/g, "$1")
    .replace(/(\*\*|__)(?=\S)(.+?)(?<=\S)\1/g, "$2")
    .replace(/~~(?=\S)(.+?)(?<=\S)~~/g, "$1")
    .replace(/(^|[^\w*])\*(?=\S)([^*]+?)(?<=\S)\*(?![\w*])/g, "$1$2")
    .replace(/(^|[^\w])_(?=\S)([^_]+?)(?<=\S)_(?!\w)/g, "$1$2");
}

/**
 * Paragraphs of a summary. A line that is wholly bold is a title of its own; the lines
 * between titles and blank lines are one paragraph, wrapped lines kept.
 */
export function reasoningParts(text: string): ReasoningPart[] {
  const out: ReasoningPart[] = [];
  let para: string[] = [];
  const flush = () => {
    const t = para.join("\n").trim();
    if (t) out.push({ title: false, text: t });
    para = [];
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) {
      flush();
      continue;
    }
    const m = TITLE.exec(line);
    if (m) {
      flush();
      out.push({ title: true, text: m[1]!.trim() });
      continue;
    }
    para.push(stripInline(line));
  }
  flush();
  return out;
}
