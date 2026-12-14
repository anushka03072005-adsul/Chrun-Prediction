// Minimal Server-Sent Events parser for a fetch() response body (EventSource cannot POST).

/** Split a text buffer into complete SSE events; returns [events' data payloads, remainder]. */
export function splitEvents(buffer: string): [string[], string] {
  const normalised = buffer.replace(/\r\n/g, "\n");
  const blocks = normalised.split("\n\n");
  const rest = blocks.pop() ?? "";
  const data = blocks
    .map((block) =>
      block
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).replace(/^ /, ""))
        .join("\n"),
    )
    .filter((d) => d.length > 0);
  return [data, rest];
}

/** Yield each event's JSON ``data`` payload as it arrives. */
export async function* parseSSE<T>(body: ReadableStream<Uint8Array>): AsyncGenerator<T> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() + "\n\n" : decoder.decode(value, { stream: true });
      const [events, rest] = splitEvents(buffer);
      buffer = rest;
      for (const data of events) yield JSON.parse(data) as T;
      if (done) return;
    }
  } finally {
    reader.releaseLock();
  }
}
