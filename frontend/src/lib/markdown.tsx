// A tiny, safe renderer for the agent's light markdown (paragraphs, bullet/numbered lists,
// **bold**, `code`, pipe tables). It builds React elements: no HTML is injected.

import type { ReactNode } from "react";

/** Inline: **bold** and `code`. */
export function inline(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).filter(Boolean);
  return parts.map((p, i) => {
    if (p.startsWith("**") && p.endsWith("**")) return <strong key={i}>{p.slice(2, -2)}</strong>;
    if (p.startsWith("`") && p.endsWith("`"))
      return (
        <code key={i} className="rounded bg-surface-2 px-1 text-[0.9em]">
          {p.slice(1, -1)}
        </code>
      );
    return p;
  });
}

const isTableRow = (l: string) => /^\s*\|.*\|\s*$/.test(l);
const cells = (l: string) => l.trim().slice(1, -1).split("|").map((c) => c.trim());

export function Markdown({ text }: { text: string }) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const out: ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i]!;
    if (!line.trim()) {
      i++;
      continue;
    }
    if (isTableRow(line)) {
      const rows: string[][] = [];
      while (i < lines.length && isTableRow(lines[i]!)) {
        if (!/^\s*\|[\s:|-]+\|\s*$/.test(lines[i]!)) rows.push(cells(lines[i]!));
        i++;
      }
      const [head, ...body] = rows;
      out.push(
        <div key={out.length} className="my-2 overflow-x-auto">
          <table className="text-sm">
            <thead>
              <tr>
                {head?.map((c, j) => (
                  <th key={j} className="border-b border-line px-2 py-1 text-left font-semibold">
                    {inline(c)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {body.map((r, k) => (
                <tr key={k}>
                  {r.map((c, j) => (
                    <td key={j} className="border-b border-line px-2 py-1">
                      {inline(c)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }
    const bullet = /^\s*[-*•]\s+/;
    const numbered = /^\s*\d+[.)]\s+/;
    if (bullet.test(line) || numbered.test(line)) {
      const ordered = numbered.test(line);
      const re = ordered ? numbered : bullet;
      const items: string[] = [];
      while (i < lines.length && re.test(lines[i]!)) items.push(lines[i++]!.replace(re, ""));
      const cls = `my-1 space-y-0.5 pl-5 ${ordered ? "list-decimal" : "list-disc"}`;
      const lis = items.map((t, j) => <li key={j}>{inline(t)}</li>);
      out.push(ordered ? <ol key={out.length} className={cls}>{lis}</ol> : <ul key={out.length} className={cls}>{lis}</ul>);
      continue;
    }
    const heading = /^#{1,6}\s+/.exec(line);
    if (heading) {
      out.push(
        <p key={out.length} className="mt-2 font-semibold">
          {inline(line.slice(heading[0].length))}
        </p>,
      );
      i++;
      continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i]!.trim() && !isTableRow(lines[i]!) && !bullet.test(lines[i]!) && !numbered.test(lines[i]!))
      para.push(lines[i++]!.replace(/\s+$/, ""));
    out.push(
      <p key={out.length} className="my-1">
        {para.flatMap((p, j) => (j ? [<br key={`b${j}`} />, ...inline(p)] : inline(p)))}
      </p>,
    );
  }
  return <>{out}</>;
}
