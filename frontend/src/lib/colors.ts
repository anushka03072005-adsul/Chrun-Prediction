// Chart colours by role (CSS variables, so light/dark swap without re-rendering logic).
// Colour follows the entity, never its rank: each contract keeps its slot on every chart.

export const CONTRACT_COLOR: Record<string, string> = {
  "Month-to-month": "var(--series-1)",
  "One year": "var(--series-2)",
  "Two year": "var(--series-3)",
};

export const C = {
  accent: "var(--accent)",
  muted: "var(--muted-fill)",
  grid: "var(--grid)",
  axis: "var(--axis)",
  ink2: "var(--ink-2)",
  surface: "var(--surface)",
  raises: "var(--raises)",
  lowers: "var(--lowers)",
  critical: "var(--critical)",
};
