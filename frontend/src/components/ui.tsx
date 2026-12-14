// Small presentational building blocks shared by all pages.

import type { ReactNode } from "react";

export function Card({
  title,
  subtitle,
  actions,
  children,
  className = "",
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-xl border border-line bg-surface p-4 shadow-sm sm:p-5 ${className}`}
    >
      {(title || actions) && (
        <header className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div>
            {title && <h2 className="text-sm font-semibold text-ink">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-ink-2">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

/** A headline number with a label and an optional note. */
export function Stat({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="rounded-xl border border-line bg-surface p-4 shadow-sm">
      <div className="text-xs font-medium text-ink-2">{label}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight text-ink">{value}</div>
      {note && <div className="mt-1 text-xs text-ink-2">{note}</div>}
    </div>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 py-6 text-sm text-ink-2">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-line border-t-accent" />
      {label}…
    </div>
  );
}

/** Placeholder block while a card's data loads. */
export function Skeleton({ className = "h-40" }: { className?: string }) {
  return <div className={`animate-pulse rounded-lg bg-surface-2 ${className}`} aria-hidden />;
}

export function ErrorBox({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-critical/40 bg-critical/10 px-4 py-3 text-sm"
    >
      <span>
        <span aria-hidden>⚠ </span>
        <strong className="font-semibold">Something went wrong:</strong> {error.message}
      </span>
      {onRetry && (
        <button
          onClick={onRetry}
          className="rounded-md border border-line bg-surface px-3 py-1 text-xs font-medium hover:bg-surface-2"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="py-8 text-center text-sm text-ink-2">{children}</p>;
}

/** Risk shown with a status icon + label, never colour alone. */
export function RiskBadge({ atRisk }: { atRisk: boolean }) {
  return atRisk ? (
    <span className="inline-flex items-center gap-1 rounded-full bg-critical/12 px-2 py-0.5 text-xs font-medium text-critical">
      <span aria-hidden>▲</span> At risk
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 rounded-full bg-good/12 px-2 py-0.5 text-xs font-medium text-good-ink">
      <span aria-hidden>●</span> Below threshold
    </span>
  );
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="mb-5">
      <h1 className="text-xl font-semibold tracking-tight text-ink">{title}</h1>
      {children && <p className="mt-1 max-w-3xl text-sm text-ink-2">{children}</p>}
    </div>
  );
}

export const inputClass =
  "rounded-md border border-line bg-surface px-2.5 py-1.5 text-sm text-ink focus:outline-2 focus:outline-accent";

export function Select<T extends string>({
  label,
  value,
  options,
  onChange,
  allLabel = "All",
}: {
  label: string;
  value: T | "";
  options: readonly T[] | { value: T; label: string }[];
  onChange: (v: T | "") => void;
  allLabel?: string | null;
}) {
  const opts = options.map((o) => (typeof o === "string" ? { value: o, label: o } : o));
  return (
    <label className="flex flex-col gap-1 text-xs font-medium text-ink-2">
      {label}
      <select
        className={inputClass}
        value={value}
        onChange={(e) => onChange(e.target.value as T | "")}
      >
        {allLabel !== null && <option value="">{allLabel}</option>}
        {opts.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}
