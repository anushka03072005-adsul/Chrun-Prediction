import { Link, useNavigate, useSearchParams } from "react-router";

import { api } from "../api/client";
import type { ContractType, CustomerFilters, InternetType, PaymentType, SortKey } from "../api/types";
import { Card, Empty, ErrorBox, PageHeader, RiskBadge, Select, Spinner, inputClass } from "../components/ui";
import { CONTRACT_COLOR } from "../lib/colors";
import { count, humanise, money, pct } from "../lib/format";
import { useApi } from "../lib/useApi";

const CONTRACTS: ContractType[] = ["Month-to-month", "One year", "Two year"];
const INTERNET: InternetType[] = ["DSL", "Fiber optic", "No"];
const PAYMENTS: PaymentType[] = [
  "Electronic check",
  "Mailed check",
  "Bank transfer (automatic)",
  "Credit card (automatic)",
];
const PAGE = 25;

const COLUMNS: { key: SortKey | null; label: string; align?: "right" }[] = [
  { key: null, label: "Customer" },
  { key: "risk", label: "Churn risk", align: "right" },
  { key: "p_churn_6m", label: "6-month churn", align: "right" },
  { key: "clv", label: "CLV (24 m)", align: "right" },
  { key: "value_at_risk", label: "Value at risk", align: "right" },
  { key: null, label: "Top driver" },
  { key: null, label: "Contract" },
  { key: "tenure", label: "Tenure", align: "right" },
];

export default function CustomersPage() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const sort = (params.get("sort") as SortKey) || "value_at_risk";
  const order = (params.get("order") as "asc" | "desc") || "desc";
  const offset = Number(params.get("offset") ?? 0);
  const scope = params.get("scope") ?? "at_risk";
  const filters: CustomerFilters = {
    at_risk: scope === "at_risk" ? true : scope === "below" ? false : undefined,
    contract: (params.get("contract") as ContractType) || undefined,
    internet_service: (params.get("internet") as InternetType) || undefined,
    payment_method: (params.get("payment") as PaymentType) || undefined,
    batch_id: params.get("batch") || undefined,
  };
  const key = params.toString();
  const page = useApi(
    (s) => api.customers({ ...filters, sort, order, limit: PAGE, offset }, s),
    [key],
  );

  const set = (k: string, v: string) => {
    const next = new URLSearchParams(params);
    if (v) next.set(k, v);
    else next.delete(k);
    if (k !== "offset") next.delete("offset");
    setParams(next, { replace: true });
  };
  const toggleSort = (k: SortKey) => {
    const next = new URLSearchParams(params);
    next.set("sort", k);
    next.set("order", sort === k && order === "desc" ? "asc" : "desc");
    next.delete("offset");
    setParams(next, { replace: true });
  };

  const d = page.data;
  return (
    <>
      <PageHeader title="At-risk customers">
        Latest scores, sorted by any column. Value at risk = churn risk × 24-month CLV (currency units).
        Select a customer for their survival outlook, drivers and recommended offers.
      </PageHeader>

      <Card className="mb-4">
        {filters.batch_id && (
          <p className="mb-3 flex items-center gap-2 text-sm">
            Showing batch <code className="text-xs">{filters.batch_id}</code>
            <button className="text-xs text-accent hover:underline" onClick={() => set("batch", "")}>
              Clear
            </button>
          </p>
        )}
        <div className="flex flex-wrap items-end gap-3">
          <Select
            label="Customers"
            value={scope}
            allLabel={null}
            options={[
              { value: "at_risk", label: "At risk only" },
              { value: "below", label: "Below threshold" },
              { value: "all", label: "All" },
            ]}
            onChange={(v) => set("scope", v === "at_risk" ? "" : v)}
          />
          <Select label="Contract" value={filters.contract ?? ""} options={CONTRACTS} onChange={(v) => set("contract", v)} />
          <Select label="Internet" value={filters.internet_service ?? ""} options={INTERNET} onChange={(v) => set("internet", v)} />
          <Select label="Payment" value={filters.payment_method ?? ""} options={PAYMENTS} onChange={(v) => set("payment", v)} />
          <form
            className="ml-auto flex items-end gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              const id = new FormData(e.currentTarget).get("id")?.toString().trim();
              if (id) navigate(`/customers/${encodeURIComponent(id)}`);
            }}
          >
            <label className="flex flex-col gap-1 text-xs font-medium text-ink-2">
              Go to customer
              <input name="id" placeholder="e.g. 1400-MMYXY" className={`${inputClass} w-40`} />
            </label>
            <button className="rounded-md bg-accent px-3 py-1.5 text-sm font-medium text-white">Open</button>
          </form>
        </div>
      </Card>

      {page.error && <ErrorBox error={page.error} onRetry={page.reload} />}
      <Card
        title={d ? `${count(d.total)} customers` : "Customers"}
        subtitle={d && d.total > 0 ? `Showing ${offset + 1}–${Math.min(offset + PAGE, d.total)}` : undefined}
      >
        <div className="-mx-4 overflow-x-auto sm:-mx-5">
          <table className="w-full min-w-[860px] text-sm">
            <thead>
              <tr className="border-b border-line text-xs text-ink-2">
                {COLUMNS.map((c) => (
                  <th
                    key={c.label}
                    className={`px-3 py-2 font-medium first:pl-4 sm:first:pl-5 ${c.align === "right" ? "text-right" : "text-left"}`}
                    aria-sort={c.key === sort ? (order === "desc" ? "descending" : "ascending") : undefined}
                  >
                    {c.key ? (
                      <button onClick={() => toggleSort(c.key!)} className="inline-flex items-center gap-1 hover:text-ink">
                        {c.label}
                        <span aria-hidden className={c.key === sort ? "text-accent" : "opacity-30"}>
                          {c.key === sort && order === "asc" ? "▲" : "▼"}
                        </span>
                      </button>
                    ) : (
                      c.label
                    )}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className={page.loading && d ? "opacity-50" : ""}>
              {d?.items.map((c) => (
                <tr
                  key={c.customer_id}
                  className="cursor-pointer border-b border-line last:border-0 hover:bg-surface-2"
                  onClick={() => navigate(`/customers/${encodeURIComponent(c.customer_id)}`)}
                >
                  <td className="px-3 py-2 pl-4 sm:pl-5">
                    <Link
                      to={`/customers/${encodeURIComponent(c.customer_id)}`}
                      className="font-medium text-accent hover:underline"
                      onClick={(e) => e.stopPropagation()}
                    >
                      {c.customer_id}
                    </Link>
                    <div className="mt-0.5">
                      <RiskBadge atRisk={c.at_risk} />
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right">
                    <div className="tabular-nums">{pct(c.risk)}</div>
                    <div className="ml-auto mt-1 h-1 w-20 overflow-hidden rounded-full bg-surface-2" aria-hidden>
                      <div className="h-full rounded-full bg-accent" style={{ width: `${c.risk * 100}%` }} />
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums">{pct(c.p_churn_6m)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{money(c.clv)}</td>
                  <td className="px-3 py-2 text-right font-medium tabular-nums">{money(c.value_at_risk)}</td>
                  <td className="px-3 py-2">{c.top_driver ? humanise(c.top_driver) : "—"}</td>
                  <td className="px-3 py-2 whitespace-nowrap">
                    <span
                      className="mr-1.5 inline-block h-2 w-2 rounded-full"
                      style={{ background: CONTRACT_COLOR[c.contract] }}
                      aria-hidden
                    />
                    {c.contract}
                  </td>
                  <td className="px-3 py-2 text-right tabular-nums">{c.tenure} m</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!d && page.loading && <Spinner label="Loading customers" />}
        {d && d.total === 0 && <Empty>No customers match these filters.</Empty>}
        {d && d.total > PAGE && (
          <div className="mt-3 flex items-center justify-end gap-2 text-sm">
            <button
              className="rounded-md border border-line px-3 py-1 disabled:opacity-40"
              disabled={offset === 0}
              onClick={() => set("offset", String(Math.max(0, offset - PAGE)))}
            >
              ← Previous
            </button>
            <span className="text-ink-2">
              Page {Math.floor(offset / PAGE) + 1} of {Math.ceil(d.total / PAGE)}
            </span>
            <button
              className="rounded-md border border-line px-3 py-1 disabled:opacity-40"
              disabled={offset + PAGE >= d.total}
              onClick={() => set("offset", String(offset + PAGE))}
            >
              Next →
            </button>
          </div>
        )}
      </Card>
    </>
  );
}
