// Number formatting. Money is in the dataset's currency units, so no currency symbol is shown.

const money0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const money2 = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });

/** 12,345 (or 12,345.67 with ``decimals``). */
export const money = (v: number, decimals = false): string =>
  (decimals ? money2 : money0).format(v);

/** 12.3K, for axis ticks. */
export const compactNumber = (v: number): string => compact.format(v);

/** 0.4567 -> "45.7%". */
export const pct = (p: number, digits = 1): string => `${(p * 100).toFixed(digits)}%`;

/** Integer with thousands separators. */
export const count = (v: number): string => money0.format(v);

/** "Fiber optic" etc. stay; snake_case action names become words. */
export const humanise = (s: string): string =>
  s.replace(/_/g, " ").replace(/\b\w/, (c) => c.toUpperCase());

/** "2026-12-14T06:25:37Z" -> local date and time. */
export const dateTime = (iso: string): string =>
  new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

export const POLICY_LABEL: Record<string, string> = {
  optimiser: "Optimiser",
  highest_value_at_risk: "Highest value at risk",
  highest_risk: "Highest risk",
  random: "Random",
};
