import { useEffect, useState } from "react";
import { Link } from "react-router";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { api } from "../api/client";
import type { CampaignResponse, CatalogueAction, ContractType, Policy } from "../api/types";
import { ChartTooltip } from "../components/ChartTooltip";
import { Card, ErrorBox, PageHeader, Select, Skeleton, Spinner, Stat, inputClass } from "../components/ui";
import { C } from "../lib/colors";
import { POLICY_LABEL, compactNumber, count, humanise, money, pct } from "../lib/format";
import { useApi } from "../lib/useApi";

const POLICIES: Policy[] = ["optimiser", "highest_value_at_risk", "highest_risk", "random"];
const CONTRACTS: ContractType[] = ["Month-to-month", "One year", "Two year"];
const SHOW = 20;

function costText(a: CatalogueAction): string {
  const c = a.cost;
  if (c.type === "pct_monthly") return `${pct(c.pct ?? 0, 0)} of monthly charge × ${c.months} months`;
  if (c.type === "fixed_monthly") return `${c.amount} per month × ${c.months} months`;
  if (c.type === "one_off") return `${c.amount} once`;
  return c.type;
}

function Comparison({ res }: { res: CampaignResponse }) {
  const data = res.comparison.map((p) => ({ ...p, label: POLICY_LABEL[p.policy] ?? p.policy }));
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 64, left: 8, bottom: 0 }}>
        <CartesianGrid horizontal={false} stroke={C.grid} />
        <XAxis type="number" tickFormatter={compactNumber} tickLine={false} axisLine={false} />
        <YAxis type="category" dataKey="label" width={150} tickLine={false} axisLine={false} />
        <Tooltip
          content={
            <ChartTooltip format={(v) => `${money(v)} currency units`} />
          }
        />
        <Bar
          isAnimationActive={false}
          dataKey="expected_saved"
          name="Expected revenue saved"
          barSize={20}
          radius={[0, 4, 4, 0]}
          label={{ position: "right", formatter: (v: number) => money(v), fill: "var(--ink-2)", fontSize: 12 }}
        >
          {data.map((d) => (
            <Cell key={d.policy} fill={d.policy === res.policy ? C.accent : C.muted} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export default function CampaignsPage() {
  const ov = useApi((s) => api.overview({ at_risk: true }, s), []);
  const fullCost = ov.data?.campaign.full_cost ?? 0;
  const [budget, setBudget] = useState<number>();
  const [policy, setPolicy] = useState<Policy>("optimiser");
  const [contract, setContract] = useState<ContractType | "">("");
  const [save, setSave] = useState(false);
  const [res, setRes] = useState<CampaignResponse>();
  const [error, setError] = useState<Error>();
  const [busy, setBusy] = useState(false);
  const [showAll, setShowAll] = useState(false);

  // Default budget: 10% of the cost of offering every at-risk customer their best plan.
  useEffect(() => {
    if (budget === undefined && fullCost > 0) setBudget(Math.round(fullCost * 0.1));
  }, [fullCost, budget]);

  const plan = async () => {
    if (!budget || budget <= 0) return;
    setBusy(true);
    setError(undefined);
    try {
      const filters = { at_risk: true, ...(contract ? { contract } : {}) };
      setRes(await api.planCampaign({ budget, policy, filters, save }));
      setShowAll(false);
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(false);
    }
  };

  const best = res && res.comparison.reduce((a, b) => (b.expected_saved > a.expected_saved ? b : a));
  const baseline = res?.comparison
    .filter((p) => p.policy !== "optimiser")
    .reduce((a, b) => (b.expected_saved > a.expected_saved ? b : a));

  return (
    <>
      <PageHeader title="Campaign planner">
        Choose which at-risk customers to contact, and with which offer, within a budget. Expected
        values are model-based and depend on the acceptance rates and costs shown below (assumptions
        in <code>business.yaml</code>).
      </PageHeader>

      {ov.error && <ErrorBox error={ov.error} onRetry={ov.reload} />}
      <Card className="mb-4">
        {ov.data ? (
          <form
            className="flex flex-wrap items-end gap-4"
            onSubmit={(e) => {
              e.preventDefault();
              void plan();
            }}
          >
            <div className="min-w-64 flex-1">
              <label htmlFor="budget" className="text-xs font-medium text-ink-2">
                Budget (currency units)
              </label>
              <div className="mt-1 flex items-center gap-3">
                <input
                  id="budget"
                  type="range"
                  min={0}
                  max={Math.ceil(fullCost)}
                  step={Math.max(1, Math.round(fullCost / 200))}
                  value={budget ?? 0}
                  onChange={(e) => setBudget(Number(e.target.value))}
                  className="flex-1 accent-[var(--accent)]"
                />
                <input
                  type="number"
                  min={1}
                  aria-label="Budget amount"
                  value={budget ?? ""}
                  onChange={(e) => setBudget(Number(e.target.value))}
                  className={`${inputClass} w-28 text-right tabular-nums`}
                />
              </div>
              <p className="mt-1 text-[11px] text-ink-2">
                {fullCost > 0
                  ? `${pct((budget ?? 0) / fullCost)} of ${money(fullCost)}, the cost of giving all ${count(ov.data.campaign.n_with_offer)} at-risk customers with a worthwhile offer their best plan`
                  : "No at-risk customer has a worthwhile offer."}
              </p>
            </div>
            <Select label="Policy" value={policy} allLabel={null} options={POLICIES.map((p) => ({ value: p, label: POLICY_LABEL[p]! }))} onChange={(v) => setPolicy((v || "optimiser") as Policy)} />
            <Select label="Contract segment" value={contract} options={CONTRACTS} onChange={setContract} allLabel="All at-risk" />
            <label className="flex items-center gap-2 pb-2 text-sm text-ink-2">
              <input type="checkbox" checked={save} onChange={(e) => setSave(e.target.checked)} />
              Save campaign
            </label>
            <button
              type="submit"
              disabled={busy || !budget}
              className="rounded-md bg-accent px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
            >
              {busy ? "Planning…" : "Plan campaign"}
            </button>
          </form>
        ) : (
          !ov.error && <Skeleton className="h-16" />
        )}
      </Card>

      {error && <ErrorBox error={error} onRetry={() => void plan()} />}
      {busy && !res && <Spinner label="Solving (the optimiser may take a few seconds)" />}

      {res && (
        <div className={busy ? "opacity-50" : ""}>
          <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Customers contacted" value={count(res.result.n_selected)} note={`of ${count(res.n_eligible)} eligible`} />
            <Stat label="Total cost" value={money(res.result.spent)} note={`budget ${money(res.budget)}`} />
            <Stat label="Expected revenue saved" value={money(res.result.expected_saved)} note={`${res.result.saved_per_unit.toFixed(2)} per unit spent`} />
            <Stat
              label="Expected net"
              value={money(res.result.net)}
              note={
                res.policy === "optimiser" && baseline && baseline.expected_saved > 0
                  ? `${pct(res.result.expected_saved / baseline.expected_saved - 1, 0)} vs best heuristic (${POLICY_LABEL[baseline.policy]})`
                  : res.solver_status
                    ? `solver: ${res.solver_status}`
                    : undefined
              }
            />
          </div>
          <div className="grid gap-4 xl:grid-cols-2">
            <Card
              title="Policies at the same budget"
              subtitle={`Expected revenue saved; ${POLICY_LABEL[res.policy]} highlighted${best ? ` · best: ${POLICY_LABEL[best.policy]}` : ""}${res.solver_status ? ` · solver ${res.solver_status}` : ""}`}
            >
              <Comparison res={res} />
              <table className="mt-2 w-full text-sm">
                <thead className="text-xs text-ink-2">
                  <tr>
                    <th className="py-1 text-left font-medium">Policy</th>
                    <th className="py-1 text-right font-medium">Contacted</th>
                    <th className="py-1 text-right font-medium">Spent</th>
                    <th className="py-1 text-right font-medium">Net</th>
                  </tr>
                </thead>
                <tbody>
                  {res.comparison.map((p) => (
                    <tr key={p.policy} className="border-t border-line">
                      <td className={`py-1.5 ${p.policy === res.policy ? "font-semibold" : ""}`}>{POLICY_LABEL[p.policy]}</td>
                      <td className="py-1.5 text-right tabular-nums">{count(p.n_selected)}</td>
                      <td className="py-1.5 text-right tabular-nums">{money(p.spent)}</td>
                      <td className="py-1.5 text-right tabular-nums">{money(p.net)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
            <Card title="Assumptions" subtitle={res.assumptions.note}>
              <h3 className="mb-1 text-xs font-semibold text-ink-2">Acceptance rate by offer type</h3>
              <div className="mb-4 grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-3">
                {Object.entries(res.assumptions.acceptance).map(([k, v]) => (
                  <div key={k} className="flex justify-between">
                    <span>{humanise(k)}</span>
                    <span className="font-medium tabular-nums">{pct(v, 0)}</span>
                  </div>
                ))}
              </div>
              <h3 className="mb-1 text-xs font-semibold text-ink-2">Offer catalogue and costs</h3>
              <ul className="space-y-1.5 text-sm">
                {res.assumptions.action_costs.map((a) => (
                  <li key={a.name} className="flex flex-wrap justify-between gap-x-3">
                    <span>{a.description}</span>
                    <span className="text-ink-2">{costText(a)}</span>
                  </li>
                ))}
              </ul>
              {res.assumptions.currency && <p className="mt-3 text-[11px] text-ink-2">Money: {res.assumptions.currency}</p>}
            </Card>
          </div>
          <Card
            className="mt-4"
            title={`Selected customers (${count(res.selected.length)})`}
            subtitle={`${POLICY_LABEL[res.policy]} · ${res.campaign_id ? `saved as campaign #${res.campaign_id}` : "not saved"} · expected value = risk reduction × CLV × acceptance`}
          >
            {res.selected.length ? (
              <div className="-mx-4 overflow-x-auto sm:-mx-5">
                <table className="w-full min-w-[640px] text-sm">
                  <thead>
                    <tr className="border-b border-line text-xs text-ink-2">
                      <th className="px-3 py-2 pl-4 text-left font-medium sm:pl-5">Customer</th>
                      <th className="px-3 py-2 text-left font-medium">Offer</th>
                      <th className="px-3 py-2 text-right font-medium">Cost</th>
                      <th className="px-3 py-2 text-right font-medium">Acceptance</th>
                      <th className="px-3 py-2 pr-4 text-right font-medium sm:pr-5">Expected value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(showAll ? res.selected : res.selected.slice(0, SHOW)).map((o) => (
                      <tr key={o.customer_id} className="border-b border-line last:border-0">
                        <td className="px-3 py-2 pl-4 sm:pl-5">
                          <Link to={`/customers/${encodeURIComponent(o.customer_id)}`} className="font-medium text-accent hover:underline">
                            {o.customer_id}
                          </Link>
                        </td>
                        <td className="px-3 py-2">{o.action.split(" + ").map(humanise).join(" + ")}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{money(o.cost, true)}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{pct(o.acceptance, 0)}</td>
                        <td className="px-3 py-2 pr-4 text-right tabular-nums sm:pr-5">{money(o.expected_value, true)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-sm text-ink-2">The budget is too small for any worthwhile offer.</p>
            )}
            {res.selected.length > SHOW && (
              <button className="mt-3 text-sm text-accent hover:underline" onClick={() => setShowAll((s) => !s)}>
                {showAll ? "Show fewer" : `Show all ${count(res.selected.length)}`}
              </button>
            )}
          </Card>
        </div>
      )}
    </>
  );
}
