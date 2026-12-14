// Shared Recharts tooltip: theme-aware surface, values in text ink beside a colour swatch.

import type { ReactNode } from "react";

interface Item {
  name?: string | number;
  value?: number | string | (number | string)[];
  color?: string;
  dataKey?: string | number;
}

export function ChartTooltip({
  active,
  payload,
  label,
  title,
  format,
}: {
  active?: boolean;
  payload?: Item[];
  label?: string | number;
  title?: (label: string | number | undefined) => ReactNode;
  format?: (value: number, name: string) => ReactNode;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-line bg-surface px-3 py-2 text-xs shadow-lg">
      <div className="mb-1 font-semibold text-ink">{title ? title(label) : label}</div>
      {payload.map((p) => (
        <div key={String(p.dataKey ?? p.name)} className="flex items-center gap-2 text-ink">
          <span className="h-2 w-2 rounded-full" style={{ background: p.color }} aria-hidden />
          <span className="text-ink-2">{p.name}</span>
          <span className="ml-auto pl-3 font-medium tabular-nums">
            {format && typeof p.value === "number"
              ? format(p.value, String(p.name))
              : String(p.value)}
          </span>
        </div>
      ))}
    </div>
  );
}
