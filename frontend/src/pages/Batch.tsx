import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";

import { api } from "../api/client";
import type { BatchStatus, DriftSummary } from "../api/types";
import { Card, ErrorBox, PageHeader } from "../components/ui";
import { count, dateTime } from "../lib/format";

const POLL_MS = 2000;
const RECENT_KEY = "retainiq.recentBatches";

function loadRecent(): string[] {
  try {
    const v: unknown = JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]");
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
  } catch {
    return [];
  }
}

const STATUS_STYLE: Record<BatchStatus["status"], { icon: string; cls: string; label: string }> = {
  queued: { icon: "◷", cls: "text-ink-2", label: "Queued" },
  running: { icon: "◔", cls: "text-accent", label: "Scoring" },
  done: { icon: "✓", cls: "text-good-ink", label: "Done" },
  failed: { icon: "✕", cls: "text-critical", label: "Failed" },
};

/** On demand: do this batch's customers look like the data the model was trained on? */
export function DriftCheck({ batchId }: { batchId: string }) {
  const [state, setState] = useState<"idle" | "loading">("idle");
  const [result, setResult] = useState<DriftSummary>();
  const [error, setError] = useState<Error>();

  const run = async () => {
    setState("loading");
    setError(undefined);
    try {
      setResult(await api.drift({ batch_id: batchId }));
    } catch (e) {
      setError(e as Error);
    } finally {
      setState("idle");
    }
  };

  if (!result)
    return (
      <div className="mt-2 text-xs">
        <button
          onClick={() => void run()}
          disabled={state === "loading"}
          className="rounded-md border border-line px-2.5 py-1 hover:bg-surface-2 disabled:opacity-60"
        >
          {state === "loading" ? "Comparing… (can take a minute)" : "Compare with training data"}
        </button>
        {error && <p role="alert" className="mt-1 text-critical">{error.message}</p>}
      </div>
    );
  const changed = result.columns.filter((c) => c.drifted).map((c) => c.column);
  return (
    <div className="mt-2 rounded-md bg-surface-2 p-2.5 text-xs" role="status">
      <p className="font-medium">
        {result.dataset_drift ? (
          <span className="text-critical">
            <span aria-hidden>⚠ </span>These customers look different from the training data
          </span>
        ) : (
          <span className="text-good-ink">
            <span aria-hidden>✓ </span>These customers look like the training data
          </span>
        )}
      </p>
      <p className="mt-1 text-ink-2">
        {result.n_drifted} of {result.n_columns} inputs differ
        {changed.length > 0 && `: ${changed.slice(0, 6).join(", ")}${changed.length > 6 ? "…" : ""}`}.{" "}
        {result.dataset_drift
          ? "Risk scores for this batch may be less reliable."
          : "The model's scores should be as reliable as in testing."}{" "}
        <a
          href={api.driftReportUrl({ batch_id: batchId })}
          target="_blank"
          rel="noreferrer"
          className="font-medium text-accent hover:underline"
        >
          Full report ↗
        </a>
      </p>
    </div>
  );
}

/** Polls one job until it finishes. */
function JobRow({ id }: { id: string }) {
  const [job, setJob] = useState<BatchStatus>();
  const [error, setError] = useState<Error>();

  useEffect(() => {
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try {
        const j = await api.batchStatus(id, ctrl.signal);
        setJob(j);
        setError(undefined);
        if (j.status === "queued" || j.status === "running") timer = setTimeout(tick, POLL_MS);
      } catch (e) {
        if ((e as Error).name === "AbortError") return;
        setError(e as Error);
        timer = setTimeout(tick, POLL_MS * 3);
      }
    };
    void tick();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [id]);

  if (error && !job) return <ErrorBox error={error} />;
  if (!job) return <div className="h-14 animate-pulse rounded-lg bg-surface-2" />;
  const s = STATUS_STYLE[job.status];
  const frac = job.n_rows ? job.n_scored / job.n_rows : 0;
  return (
    <div className="rounded-lg border border-line p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
        <div>
          <span className="font-medium">{job.filename ?? "upload"}</span>
          <span className="ml-2 text-xs text-ink-2">{dateTime(job.created_at)}</span>
        </div>
        <span className={`font-medium ${s.cls}`}>
          <span aria-hidden>{s.icon} </span>
          {s.label}
        </span>
      </div>
      <div
        className="mt-2 h-2 overflow-hidden rounded-full bg-surface-2"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={job.n_rows}
        aria-valuenow={job.n_scored}
        aria-label={`${job.n_scored} of ${job.n_rows} rows scored`}
      >
        <div
          className={`h-full rounded-full transition-all ${job.status === "failed" ? "bg-critical" : "bg-accent"} ${job.status === "queued" ? "animate-pulse" : ""}`}
          style={{ width: `${job.status === "done" ? 100 : Math.max(frac * 100, job.status === "running" ? 4 : 0)}%` }}
        />
      </div>
      <div className="mt-1.5 flex flex-wrap justify-between gap-2 text-xs text-ink-2">
        <span>
          {count(job.n_scored)} / {count(job.n_rows)} rows scored
          {job.finished_at && ` · finished ${dateTime(job.finished_at)}`}
        </span>
        {job.status === "done" && (
          <Link to={`/customers?scope=all&batch=${job.id}`} className="font-medium text-accent hover:underline">
            View scored customers →
          </Link>
        )}
      </div>
      {job.status === "done" && <DriftCheck batchId={job.id} />}
      {job.error && (
        <p role="alert" className="mt-2 text-sm text-critical">
          {job.error}
        </p>
      )}
    </div>
  );
}

export default function BatchPage() {
  const [file, setFile] = useState<File | null>(null);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error>();
  const [jobs, setJobs] = useState<string[]>(loadRecent);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => localStorage.setItem(RECENT_KEY, JSON.stringify(jobs.slice(0, 10))), [jobs]);

  const upload = async () => {
    if (!file) return;
    setBusy(true);
    setError(undefined);
    try {
      const res = await api.uploadBatch(file);
      setJobs((j) => [res.job_id, ...j.filter((x) => x !== res.job_id)].slice(0, 10));
      setFile(null);
      if (input.current) input.current.value = "";
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader title="Batch scoring">
        Upload a CSV in the Telco format: <code>customerID</code>, the 19 feature columns and,
        optionally, <code>Churn</code>. It is validated on upload, then scored in the background;
        progress updates below. Up to 20 MB.
      </PageHeader>
      <Card className="mb-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            const f = e.dataTransfer.files[0];
            if (f) setFile(f);
          }}
          className={`flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-10 text-center transition-colors ${drag ? "border-accent bg-accent/5" : "border-line"}`}
        >
          <p className="text-sm">
            {file ? (
              <>
                <strong>{file.name}</strong> <span className="text-ink-2">({(file.size / 1024).toFixed(1)} KB)</span>
              </>
            ) : (
              "Drop a CSV file here, or"
            )}
          </p>
          <div className="mt-3 flex gap-2">
            <label className="cursor-pointer rounded-md border border-line px-3 py-1.5 text-sm hover:bg-surface-2">
              {file ? "Choose another" : "Choose file"}
              <input
                ref={input}
                type="file"
                accept=".csv,text/csv"
                className="sr-only"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </label>
            <button
              onClick={() => void upload()}
              disabled={!file || busy}
              className="rounded-md bg-accent px-4 py-1.5 text-sm font-medium text-white disabled:opacity-50"
            >
              {busy ? "Uploading…" : "Upload and score"}
            </button>
          </div>
        </div>
        {error && (
          <div className="mt-3">
            <ErrorBox error={error} />
          </div>
        )}
      </Card>
      <Card
        title="Recent jobs"
        subtitle="Jobs started from this browser"
        actions={
          jobs.length > 0 && (
            <button className="text-xs text-ink-2 hover:text-ink" onClick={() => setJobs([])}>
              Clear list
            </button>
          )
        }
      >
        {jobs.length ? (
          <div className="space-y-2">
            {jobs.map((id) => (
              <JobRow key={id} id={id} />
            ))}
          </div>
        ) : (
          <p className="py-6 text-center text-sm text-ink-2">No uploads yet.</p>
        )}
      </Card>
    </>
  );
}
