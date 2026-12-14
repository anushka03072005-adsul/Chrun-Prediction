import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { errorMessage, query } from "../api/client";
import { money, pct } from "../lib/format";
import { Markdown } from "../lib/markdown";
import { parseSSE, splitEvents } from "../lib/sse";

function stream(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(ch));
      c.close();
    },
  });
}

describe("SSE parsing", () => {
  it("splits complete events and keeps the remainder", () => {
    const [events, rest] = splitEvents('event: a\ndata: {"x":1}\n\nevent: b\ndata: {"x"');
    expect(events).toEqual(['{"x":1}']);
    expect(rest).toBe('event: b\ndata: {"x"');
  });

  it("reassembles events split across network chunks", async () => {
    const out: unknown[] = [];
    const body = stream([
      'event: tool_call\ndata: {"type":"tool_call",',
      '"name":"q"}\n\nevent: answer\r\ndata: {"type":"answer","content":"ok"}\r\n\r\n',
      'data: {"type":"tail"}',
    ]);
    for await (const e of parseSSE(body)) out.push(e);
    expect(out).toEqual([
      { type: "tool_call", name: "q" },
      { type: "answer", content: "ok" },
      { type: "tail" },
    ]);
  });
});

describe("API helpers", () => {
  it("formats FastAPI validation errors", () => {
    const body = { detail: [{ field: "contract", message: "Input should be 'One year'" }] };
    expect(errorMessage(422, body)).toBe("contract: Input should be 'One year'");
    expect(errorMessage(404, { detail: "not found" })).toBe("not found");
    expect(errorMessage(500, null)).toBe("Request failed (HTTP 500)");
  });

  it("builds query strings without empty values", () => {
    expect(query({ a: 1, b: undefined, c: "", d: true })).toBe("?a=1&d=true");
    expect(query({})).toBe("");
  });

  it("formats money without a currency symbol", () => {
    expect(money(5888.907)).toBe("5,889");
    expect(money(1922.4321, true)).toBe("1,922.43");
    expect(pct(0.9461)).toBe("94.6%");
  });
});

describe("Markdown", () => {
  it("renders bold, lists and tables, and never injects HTML", () => {
    const { container } = render(
      <Markdown
        text={"**712** at risk\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<img src=x onerror=alert(1)>"}
      />,
    );
    expect(screen.getByText("712").tagName).toBe("STRONG");
    expect(container.querySelectorAll("li")).toHaveLength(2);
    expect(container.querySelectorAll("td")).toHaveLength(2);
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getByText("<img src=x onerror=alert(1)>")).toBeTruthy();
  });
});
