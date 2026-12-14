import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api } from "../api/client";
import type { KMCurve, ModelInfo, Overview } from "../api/types";
import { ChartTooltip } from "../components/ChartTooltip";
import { Card, ErrorBox, PageHeader, Skeleton, Stat } from "../components/ui";
import { C, CONTRACT_COLOR } from "../lib/colors";
import { compactNumber, count, dateTime, money, pct } from "../lib/format";
import { useApi } from "../lib/useApi";

/** Legend labels in text ink; the swatch beside them carries the series colour. */
const legendText = (value: string) => <span style={{ color: "var(--ink-2)" }}>{value}</span>;

function RiskHistogram({ ov }: { ov: Overview }) {
  const data = ov.risk_histogram.map((b) => ({
    bin: `${pct(b.lower, 0)}–${pct(b.upper, 0)}`,
    mid: (b.lower + b.upper) / 2,
    "At risk": b.n_at_risk,
    "Below threshold": b.n_not_at_risk,
  }));
  // Bin containing the threshold, for the reference line on the category axis.
  const thresholdBin = data.find((_, i) => {
    const b = ov.risk_histogram[i]!;
    return ov.threshold >= b.lower && ov.threshold < b.upper;
  })?.bin;
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 16, right: 8, left: 0, bottom: 0 }} barCategoryGap={2}>
        <CartesianGrid vertical={false} stroke={C.grid} />
        <XAxis dataKey="bin" tickLine={false} axisLine={{ stroke: C.axis }} interval={3} />
        <YAxis tickLine={false} axisLine={false} width={40} allowDecimals={false} />
        <Tooltip
          content={<ChartTooltip title={(l) => `Churn risk ${l}`} format={(v) => `${count(v)} customers`} />}
        />
        <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12 }} formatter={legendText} />
        <Bar isAnimationActive={false} dataKey="Below threshold" stackId="r" fill={C.muted} stroke={C.surface} strokeWidth={1} />
        <Bar isAnimationActive={false} dataKey="At risk" stackId="r" fill={C.accent} stroke={C.surface} strokeWidth={1} radius={[4, 4, 0, 0]} />
        {thresholdBin && (
          <ReferenceLine
            x={thresholdBin}
            stroke={C.critical}
            strokeDasharray="4 3"
            label={{ value: `threshold ${ov.threshold}`, position: "top", fill: C.ink2, fontSize: 11 }}
          />
        )}
      </BarChart>
    </ResponsiveContainer>
  );
}

function KMChart({ curves }: { curves: KMCurve[] }) {
  const maxMonth = Math.max(0, ...curves.map((c) => c.months.length - 1));
  const data = Array.from({ length: maxMonth + 1 }, (_, m) => {
    const row: Record<string, number> = { month: m };
    for (const c of curves) {
      const v = c.survival[m];
      if (v !== undefined) row[c.contract] = v;
    }
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={data} margin={{ top: 8, right: 96, left: 0, bottom: 14 }}>
        <CartesianGrid vertical={false} stroke={C.grid} />
        <XAxis
          dataKey="month"
          type="number"
          domain={[0, maxMonth]}
          tickLine={false}
          axisLine={{ stroke: C.axis }}
          label={{ value: "Tenure (months)", position: "insideBottom", offset: -8, fill: C.ink2, fontSize: 12 }}
        />
        <YAxis
          domain={[0, 1]}
          tickFormatter={(v: number) => pct(v, 0)}
          tickLine={false}
          axisLine={false}
          width={44}
        />
        <Tooltip
          content={<ChartTooltip title={(l) => `Month ${l}`} format={(v) => pct(v)} />}
        />
        <Legend iconType="plainline" wrapperStyle={{ fontSize: 12, paddingTop: 12 }} formatter={legendText} />
        {curves.map((c) => (
          <Line
            key={c.contract}
            dataKey={c.contract}
            stroke={CONTRACT_COLOR[c.contract] ?? C.accent}
            strokeWidth={2}
            dot={false}
            type="stepAfter"
            isAnimationActive={false}
            label={(p: { index: number; x: number; y: number }) =>
              p.index === c.survival.length - 1 ? (
                <text key={c.contract} x={p.x + 6} y={p.y + 4} fontSize={11} fill="var(--ink-2)">
                  {c.contract}
                </text>
              ) : (
                <g key={p.index} />
              )
            }
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

function SegmentBars({ ov }: { ov: Overview }) {
  const data = ov.segments.map((s) => ({ ...s, label: s.contract }));
  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 56, left: 8, bottom: 0 }}>
        <XAxis type="number" hide />
        <YAxis type="category" dataKey="label" width={110} tickLine={false} axisLine={false} />
        <Tooltip
          content={
            <ChartTooltip format={(v) => `${money(v)} currency units`} />
          }
        />
        <Bar
          isAnimationActive={false}
          dataKey="value_at_risk"
          name="Value at risk"
          barSize={22}
          radius={[0, 4, 4, 0]}
          label={{ position: "right", formatter: (v: number) => compactNumber(v), fill: "var(--ink-2)", fontSize: 12 }}
        >
          {data.map((d) => (
            <Cell key={d.contract} fill={CONTRACT_COLOR[d.contract] ?? C.accent} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function ModelCard({ info }: { info: ModelInfo }) {
  const r = info.risk_model;
  const s = info.survival_model;
  const m = r.test_metrics ?? {};
  const chosen = (s.test_metrics?.[s.chosen_model ?? ""] ?? {}) as Record<string, number>;
  const rows: [string, string][] = [
    ["Risk model", `${r.candidate ?? "?"} (${r.calibration ?? "uncalibrated"})`],
    ["Decision threshold", String(r.threshold)],
    ["Test ROC AUC", m.roc_auc !== undefined ? m.roc_auc.toFixed(3) : "—"],
    ["Test PR AUC", m.pr_auc !== undefined ? m.pr_auc.toFixed(3) : "—"],
    ["Recall / precision", m.recall !== undefined && m.precision !== undefined ? `${pct(m.recall)} / ${pct(m.precision)}` : "—"],
    ["Survival model", s.chosen_model ?? "—"],
    ["Survival C-index (Harrell)", chosen.c_index_harrell !== undefined ? chosen.c_index_harrell.toFixed(3) : "—"],
    ["Integrated Brier", chosen.integrated_brier !== undefined ? chosen.integrated_brier.toFixed(3) : "—"],
    ["Risk model trained", r.trained_at ? dateTime(r.trained_at) : "—"],
  ];
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-ink-2">{k}</dt>
          <dd className="text-right font-medium tabular-nums">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export default function OverviewPage() {
  const ov = useApi((s) => api.overview({}, s), []);
  const info = useApi((s) => api.modelInfo(s), []);
  const o = ov.data;

  return (
    <>
      <PageHeader title="Overview">
        Churn risk and value across all scored customers. Money is in the dataset's currency units;
        values depend on the assumptions in <code>business.yaml</code>.
      </PageHeader>
      {ov.error && <ErrorBox error={ov.error} onRetry={ov.reload} />}

      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        {o ? (
          <>
            <Stat label="Scored customers" value={count(o.n_customers)} note={`mean risk ${pct(o.mean_risk)}`} />
            <Stat
              label="At risk"
              value={count(o.n_at_risk)}
              note={`${pct(o.n_customers ? o.n_at_risk / o.n_customers : 0)} at or above risk ${o.threshold}`}
            />
            <Stat
              label="Value at risk (all)"
              value={money(o.total_value_at_risk)}
              note="risk × 24-month CLV, currency units"
            />
            <Stat
              label="Value at risk (at-risk customers)"
              value={money(o.at_risk_value_at_risk)}
              note={`${pct(o.total_value_at_risk ? o.at_risk_value_at_risk / o.total_value_at_risk : 0)} of the total`}
            />
          </>
        ) : (
          !ov.error && Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-24" />)
        )}
      </div>

      {o && o.n_customers === 0 && (
        <Card>
          <p className="text-sm text-ink-2">
            No customers have been scored yet. Upload a CSV on the Batch scoring page.
          </p>
        </Card>
      )}

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Churn-risk distribution" subtitle="Customers per 5-point risk band (latest scores)">
          {o ? <RiskHistogram ov={o} /> : <Skeleton className="h-64" />}
        </Card>
        <Card
          title="Retention by contract (Kaplan–Meier)"
          subtitle={
            o
              ? `Share still a customer by tenure, from observed churn labels of ${count(o.n_labelled)} customers`
              : "Share still a customer by tenure"
          }
        >
          {o ? (
            o.km_by_contract.length ? (
              <KMChart curves={o.km_by_contract} />
            ) : (
              <p className="py-8 text-center text-sm text-ink-2">No churn labels in the scored data.</p>
            )
          ) : (
            <Skeleton className="h-64" />
          )}
        </Card>
        <Card title="Value at risk by contract" subtitle="Sum of risk × CLV, currency units">
          {o ? (
            <>
              <SegmentBars ov={o} />
              <table className="mt-2 w-full text-sm">
                <thead className="text-xs text-ink-2">
                  <tr>
                    <th className="py-1 text-left font-medium">Contract</th>
                    <th className="py-1 text-right font-medium">Customers</th>
                    <th className="py-1 text-right font-medium">At risk</th>
                    <th className="py-1 text-right font-medium">Mean risk</th>
                  </tr>
                </thead>
                <tbody>
                  {o.segments.map((s) => (
                    <tr key={s.contract} className="border-t border-line">
                      <td className="py-1.5">
                        <span
                          className="mr-2 inline-block h-2 w-2 rounded-full"
                          style={{ background: CONTRACT_COLOR[s.contract] }}
                          aria-hidden
                        />
                        {s.contract}
                      </td>
                      <td className="py-1.5 text-right tabular-nums">{count(s.n)}</td>
                      <td className="py-1.5 text-right tabular-nums">{count(s.n_at_risk)}</td>
                      <td className="py-1.5 text-right tabular-nums">{pct(s.mean_risk)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <Skeleton className="h-48" />
          )}
        </Card>
        <Card title="Model" subtitle="Held-out test metrics from the training run">
          {info.error ? (
            <ErrorBox error={info.error} onRetry={info.reload} />
          ) : info.data ? (
            <>
              <ModelCard info={info.data} />
              <p className="mt-3 break-all text-[11px] text-ink-2">Version {info.data.model_version}</p>
            </>
          ) : (
            <Skeleton className="h-48" />
          )}
        </Card>
      </div>
    </>
  );
}
