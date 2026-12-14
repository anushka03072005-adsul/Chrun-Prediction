import { useEffect, useRef, useState } from "react";

import { chat } from "../api/client";
import type { TraceStep } from "../api/types";
import { Card, PageHeader, inputClass } from "../components/ui";
import { Markdown } from "../lib/markdown";

interface Turn {
  role: "user" | "assistant";
  content: string;
  trace?: TraceStep[];
  pending?: string[]; // tools called so far while streaming
  error?: string;
}

const SUGGESTIONS = [
  "How many customers are at risk, and which one has the highest value at risk?",
  "Why might customer 1400-MMYXY churn, and what should we offer them?",
  "With a budget of 2000, which customers should we contact?",
  "How well does the churn model perform on held-out data?",
];

function Trace({ trace }: { trace: TraceStep[] }) {
  if (!trace.length) return null;
  return (
    <details className="mt-2 rounded-md border border-line bg-surface-2/60 text-xs">
      <summary className="cursor-pointer px-3 py-1.5 text-ink-2 select-none">
        Tool calls ({trace.length}): {trace.map((t) => t.tool).join(", ")}
      </summary>
      <ol className="space-y-2 px-3 pb-3">
        {trace.map((t, i) => (
          <li key={i}>
            <div className="font-semibold text-ink">
              {i + 1}. {t.tool}
              <span className="font-normal text-ink-2"> ({JSON.stringify(t.arguments)})</span>
            </div>
            <pre className="mt-1 max-h-64 overflow-auto rounded bg-surface p-2 text-[11px] leading-snug">
              {JSON.stringify(t.result, null, 2)}
            </pre>
          </li>
        ))}
      </ol>
    </details>
  );
}

export default function AgentPage() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const ctrl = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);

  // Braces matter: scrollIntoView returns a Promise in recent browsers, and a value returned
  // from an effect is treated as its clean-up function.
  useEffect(() => {
    end.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [turns]);
  useEffect(() => () => ctrl.current?.abort(), []);

  const update = (fn: (t: Turn) => Turn) =>
    setTurns((ts) => [...ts.slice(0, -1), fn(ts[ts.length - 1]!)]);

  const ask = async (question: string) => {
    const q = question.trim();
    if (!q || busy) return;
    const history = turns
      .filter((t) => !t.error && t.content)
      .map((t) => ({ role: t.role, content: t.content }))
      .slice(-20);
    setTurns((ts) => [...ts, { role: "user", content: q }, { role: "assistant", content: "", pending: [] }]);
    setInput("");
    setBusy(true);
    ctrl.current = new AbortController();
    try {
      for await (const ev of chat(q, history, ctrl.current.signal)) {
        if (ev.type === "tool_call") update((t) => ({ ...t, pending: [...(t.pending ?? []), ev.name] }));
        else if (ev.type === "answer")
          update((t) => ({ ...t, content: ev.content, trace: ev.trace, pending: undefined }));
        else if (ev.type === "error") update((t) => ({ ...t, error: ev.message, pending: undefined }));
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError")
        update((t) => ({ ...t, error: (e as Error).message, pending: undefined }));
    } finally {
      update((t) => (t.pending ? { ...t, pending: undefined, error: t.error ?? "Stopped." } : t));
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader title="Ask RetainIQ">
        A retention analyst that answers from the database through read-only tools. Every number
        in an answer comes from a tool result; open “Tool calls” under an answer to check them.
      </PageHeader>
      <Card className="flex min-h-[60vh] flex-col">
        <div className="flex-1 space-y-4" aria-live="polite">
          {turns.length === 0 && (
            <div className="py-6">
              <p className="mb-3 text-sm text-ink-2">Try one of these:</p>
              <div className="grid gap-2 sm:grid-cols-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => void ask(s)}
                    className="rounded-lg border border-line px-3 py-2 text-left text-sm hover:bg-surface-2"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {turns.map((t, i) =>
            t.role === "user" ? (
              <div key={i} className="flex justify-end">
                <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-accent px-4 py-2 text-sm text-white">{t.content}</div>
              </div>
            ) : (
              <div key={i} className="max-w-[95%] text-sm leading-relaxed">
                {t.pending && (
                  <div role="status" className="flex items-center gap-2 text-ink-2">
                    <span className="h-3 w-3 animate-spin rounded-full border-2 border-line border-t-accent" />
                    {t.pending.length ? `Calling ${t.pending.join(" → ")}…` : "Thinking…"}
                  </div>
                )}
                {t.content && (
                  <div className="rounded-2xl rounded-bl-sm border border-line bg-surface-2/50 px-4 py-2">
                    <Markdown text={t.content} />
                  </div>
                )}
                {t.error && (
                  <div role="alert" className="mt-1 rounded-md border border-critical/40 bg-critical/10 px-3 py-2 text-sm">
                    <span aria-hidden>⚠ </span>
                    {t.error}
                  </div>
                )}
                {t.trace && <Trace trace={t.trace} />}
              </div>
            ),
          )}
          <div ref={end} />
        </div>
        <form
          className="mt-4 flex gap-2 border-t border-line pt-4"
          onSubmit={(e) => {
            e.preventDefault();
            void ask(input);
          }}
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about customers, risk, offers or a campaign budget…"
            maxLength={2000}
            className={`${inputClass} flex-1`}
            aria-label="Question"
          />
          {busy ? (
            <button type="button" onClick={() => ctrl.current?.abort()} className="rounded-md border border-line px-4 py-2 text-sm">
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!input.trim()} className="rounded-md bg-accent px-4 py-2 text-sm font-medium text-white disabled:opacity-50">
              Ask
            </button>
          )}
          {turns.length > 0 && !busy && (
            <button type="button" onClick={() => setTurns([])} className="rounded-md px-3 py-2 text-sm text-ink-2 hover:bg-surface-2">
              Clear
            </button>
          )}
        </form>
      </Card>
    </>
  );
}
