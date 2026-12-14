import { Link, useParams } from "react-router";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { ApiError, api } from "../api/client";
import type { CustomerProfile, Driver, Recommendation } from "../api/types";
import { ChartTooltip } from "../components/ChartTooltip";
import { Card, ErrorBox, PageHeader, RiskBadge, Skeleton, Stat } from "../components/ui";
import { C } from "../lib/colors";
import { dateTime, humanise, money, pct } from "../lib/format";
import { useApi } from "../lib/useApi";

function SurvivalChart({ curve }: { curve: number[] }) {
  const data = curve.map((p, m) => ({ month: m, p }));
  return (
    <ResponsiveContainer width="100%" height={240}>
      <LineChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 14 }}>
        <CartesianGrid vertical={false} stroke={C.grid} />
        <XAxis
          dataKey="month"
          type="number"
          domain={[0, curve.length - 1]}
          ticks={[0, 3, 6, 12, 18, 24].filter((t) => t < curve.length)}
          tickLine={false}
          axisLine={{ stroke: C.axis }}
          label={{ value: "Months from now", position: "insideBottom", offset: -8, fill: C.ink2, fontSize: 12 }}
        />
        <YAxis domain={[0, 1]} tickFormatter={(v: number) => pct(v, 0)} tickLine={false} axisLine={false} width={44} />
        <Tooltip
          content={<ChartTooltip title={(l) => `In ${l} months`} format={(v) => `${pct(v)} still a customer`} />}
        />
        {[6, 12].map((m) =>
          m < curve.length ? <ReferenceLine key={m} x={m} stroke={C.axis} strokeDasharray="3 3" /> : null,
        )}
        <Line dataKey="p" name="P(still a customer)" stroke={C.accent} strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

function DriverChart({ drivers }: { drivers: Driver[] }) {
  const data = [...drivers]
    .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))
    .map((d) => ({ ...d, label: `${humanise(d.feature)} = ${d.value}` }));
  return (
    <ResponsiveContainer width="100%" height={Math.max(160, data.length * 40)}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 0 }}>
        <CartesianGrid horizontal={false} stroke={C.grid} />
        <XAxis type="number" tickLine={false} axisLine={false} tickFormatter={(v: number) => v.toFixed(2)} />
        <YAxis type="category" dataKey="label" width={210} tickLine={false} axisLine={false} />
        <ReferenceLine x={0} stroke={C.axis} />
        <Tooltip
          content={
            <ChartTooltip format={(v) => `${v > 0 ? "+" : ""}${v.toFixed(3)} log-odds (${v > 0 ? "raises" : "lowers"} risk)`} />
          }
        />
        <Bar isAnimationActive={false} dataKey="shap" name="SHAP contribution" barSize={18} radius={4}>
          {data.map((d) => (
            <Cell key={d.label} fill={d.shap > 0 ? C.raises : C.lowers} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function ActionCard({ rec, riskBefore }: { rec: Recommendation; riskBefore: number }) {
  return (
    <article className="flex flex-col rounded-lg border border-line bg-surface p-4">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="rounded-full bg-accent/10 px-2 py-0.5 text-xs font-semibold text-accent">
          Option {rec.rank}
        </span>
        <span className="text-xs text-ink-2">{rec.actions.length} action{rec.actions.length > 1 ? "s" : ""}</span>
      </div>
      <ul className="mb-3 list-disc space-y-0.5 pl-4 text-sm">
        {rec.description.split("; ").map((d) => (
          <li key={d}>{d}</li>
        ))}
      </ul>
      <div className="mt-auto grid grid-cols-3 gap-2 border-t border-line pt-3 text-center">
        <div>
          <div className="text-[11px] text-ink-2">Risk</div>
          <div className="text-sm font-semibold tabular-nums">
            {pct(riskBefore, 0)} <span className="text-ink-2" aria-label="to">→</span> {pct(rec.risk_after, 0)}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-ink-2">Cost</div>
          <div className="text-sm font-semibold tabular-nums">{money(rec.cost, true)}</div>
        </div>
        <div>
          <div className="text-[11px] text-ink-2">Net value</div>
          <div className="text-sm font-semibold tabular-nums text-good-ink">+{money(rec.expected_net_value, true)}</div>
        </div>
      </div>
    </article>
  );
}

const PROFILE_KEYS = [
  "tenure",
  "Contract",
  "MonthlyCharges",
  "TotalCharges",
  "InternetService",
  "PaymentMethod",
  "TechSupport",
  "OnlineSecurity",
  "PaperlessBilling",
  "SeniorCitizen",
  "Partner",
  "Dependents",
];

function Body({ c }: { c: CustomerProfile }) {
  return (
    <>
      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Churn risk (classifier)" value={pct(c.risk)} note={<RiskBadge atRisk={c.at_risk} />} />
        <Stat
          label="Churn within 6 months"
          value={pct(c.outlook.p_churn_6m)}
          note={`survival model · 3 m ${pct(c.outlook.p_churn_3m)} · 12 m ${pct(c.outlook.p_churn_12m)}`}
        />
        <Stat label="CLV (24 months)" value={money(c.outlook.clv)} note="expected revenue, currency units" />
        <Stat label="Value at risk" value={money(c.risk * c.outlook.clv)} note="churn risk × CLV" />
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Survival outlook" subtitle="Probability the customer is still with us, by month (survival model)">
          <SurvivalChart curve={c.survival_curve} />
        </Card>
        <Card
          title="Why this risk? Top drivers"
          subtitle={
            <>
              SHAP contributions in log-odds:{" "}
              <span className="font-medium text-raises">■ raises risk</span>{" "}
              <span className="font-medium text-lowers">■ lowers risk</span>
            </>
          }
        >
          {c.drivers.length ? <DriverChart drivers={c.drivers} /> : <p className="text-sm text-ink-2">No drivers stored.</p>}
        </Card>
      </div>
      <Card
        className="mt-4"
        title="Recommended actions"
        subtitle="Net value = (risk before − risk after) × CLV − cost. Associations learned from data, not guaranteed effects; costs are business.yaml assumptions."
      >
        {c.recommendations.length ? (
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {c.recommendations.map((r) => (
              <ActionCard key={r.rank} rec={r} riskBefore={c.risk} />
            ))}
          </div>
        ) : (
          <p className="text-sm text-ink-2">No catalogue offer has a positive expected net value for this customer.</p>
        )}
      </Card>
      <Card className="mt-4" title="Profile">
        <dl className="grid grid-cols-2 gap-x-6 gap-y-2 text-sm sm:grid-cols-3 lg:grid-cols-4">
          {PROFILE_KEYS.filter((k) => k in c.features).map((k) => (
            <div key={k}>
              <dt className="text-xs text-ink-2">{k}</dt>
              <dd className="font-medium">{String(c.features[k])}</dd>
            </div>
          ))}
          {c.churn_observed !== null && (
            <div>
              <dt className="text-xs text-ink-2">Observed churn label</dt>
              <dd className="font-medium">{c.churn_observed ? "Churned" : "Stayed"}</dd>
            </div>
          )}
        </dl>
        <p className="mt-3 text-[11px] text-ink-2">
          Scored {dateTime(c.scored_at)} · model {c.model_version}
        </p>
      </Card>
    </>
  );
}

export default function CustomerDetailPage() {
  const { id = "" } = useParams();
  const q = useApi((s) => api.customer(id, s), [id]);
  return (
    <>
      <Link to="/customers" className="mb-2 inline-block text-sm text-accent hover:underline">
        ← All customers
      </Link>
      <PageHeader title={`Customer ${id}`} />
      {q.error ? (
        q.error instanceof ApiError && q.error.status === 404 ? (
          <Card>
            <p className="text-sm">
              Customer <strong>{id}</strong> has not been scored. Score them on the Batch scoring page.
            </p>
          </Card>
        ) : (
          <ErrorBox error={q.error} onRetry={q.reload} />
        )
      ) : q.data ? (
        <Body c={q.data} />
      ) : (
        <div className="grid gap-4">
          <Skeleton className="h-24" />
          <Skeleton className="h-64" />
        </div>
      )}
    </>
  );
}
