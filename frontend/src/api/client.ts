// Thin fetch wrapper over the RetainIQ API. All requests go to /api (proxied to FastAPI).

import type {
  AgentEvent,
  BatchAccepted,
  BatchStatus,
  CampaignResponse,
  CustomerFilters,
  CustomerPage,
  CustomerProfile,
  DriftSummary,
  Health,
  ModelInfo,
  Overview,
  Policy,
  SortKey,
} from "./types";
import { parseSSE } from "../lib/sse";

// Same-origin "/api" by default (Vite proxy in dev, nginx in Docker). A dashboard hosted
// elsewhere (e.g. Firebase Hosting) is built with VITE_API_BASE=https://<api-host>.
export const API_BASE = ((import.meta.env.VITE_API_BASE as string | undefined) ?? "/api").replace(
  /\/+$/,
  "",
);

/** An API error with the HTTP status and the server's message. */
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Turn FastAPI error bodies ({detail: string | [{field, message}]}) into one line. */
export function errorMessage(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail))
    return detail
      .map((d: { field?: string | null; message?: string }) =>
        d.field ? `${d.field}: ${d.message}` : (d.message ?? ""),
      )
      .join("; ");
  return `Request failed (HTTP ${status})`;
}

async function request<T>(path: string, init?: RequestInit, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Cannot reach the RetainIQ API. Is the backend running?");
  }
  const body: unknown = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, errorMessage(res.status, body));
  return body as T;
}

/** Query string from defined, non-empty values. */
export function query(params: Record<string, string | number | boolean | undefined>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params))
    if (v !== undefined && v !== "") q.set(k, String(v));
  const s = q.toString();
  return s ? `?${s}` : "";
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: (s?: AbortSignal) => request<Health>("/health", undefined, s),
  modelInfo: (s?: AbortSignal) => request<ModelInfo>("/model/info", undefined, s),
  overview: (f: CustomerFilters = {}, s?: AbortSignal) =>
    request<Overview>(`/overview${query({ ...f })}`, undefined, s),
  customers: (
    f: CustomerFilters & { sort?: SortKey; order?: "asc" | "desc"; limit?: number; offset?: number },
    s?: AbortSignal,
  ) => request<CustomerPage>(`/customers${query({ ...f })}`, undefined, s),
  customer: (id: string, s?: AbortSignal) =>
    request<CustomerProfile>(`/customers/${encodeURIComponent(id)}`, undefined, s),
  planCampaign: (
    body: { budget: number; policy: Policy; filters: CustomerFilters; save: boolean },
    s?: AbortSignal,
  ) => request<CampaignResponse>("/campaigns/plan", json(body), s),
  uploadBatch: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<BatchAccepted>("/batch", { method: "POST", body: form });
  },
  drift: (f: CustomerFilters = {}, s?: AbortSignal) =>
    request<DriftSummary>(`/monitoring/drift${query({ ...f })}`, undefined, s),
  /** Evidently's full HTML report (opened in a new tab, not fetched). */
  driftReportUrl: (f: CustomerFilters = {}) => `${API_BASE}/monitoring/drift/report${query({ ...f })}`,
  batchStatus: (id: string, s?: AbortSignal) =>
    request<BatchStatus>(`/batch/${encodeURIComponent(id)}`, undefined, s),
};

/** Stream the agent's events (Server-Sent Events over a POST). */
export async function* chat(
  message: string,
  history: { role: "user" | "assistant"; content: string }[],
  signal?: AbortSignal,
): AsyncGenerator<AgentEvent> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/agent/chat`, { ...json({ message, history }), signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Cannot reach the RetainIQ API. Is the backend running?");
  }
  if (!res.ok || !res.body) {
    const body: unknown = await res.json().catch(() => null);
    throw new ApiError(res.status, errorMessage(res.status, body));
  }
  yield* parseSSE<AgentEvent>(res.body);
}
