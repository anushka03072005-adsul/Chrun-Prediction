// Response types mirroring backend/app/schemas.py (Pydantic models).

export type Policy = "random" | "highest_risk" | "highest_value_at_risk" | "optimiser";
export type ContractType = "Month-to-month" | "One year" | "Two year";
export type InternetType = "DSL" | "Fiber optic" | "No";
export type PaymentType =
  | "Electronic check"
  | "Mailed check"
  | "Bank transfer (automatic)"
  | "Credit card (automatic)";
export type SortKey = "value_at_risk" | "risk" | "clv" | "p_churn_6m" | "tenure";

export interface Driver {
  feature: string;
  value: string;
  shap: number;
  direction: string;
}

export interface Outlook {
  p_churn_3m: number;
  p_churn_6m: number;
  p_churn_12m: number;
  clv: number;
}

export interface Recommendation {
  rank: number;
  action: string;
  actions: string[];
  description: string;
  risk_after: number;
  risk_reduction: number;
  cost: number;
  expected_net_value: number;
}

export interface CustomerSummary {
  customer_id: string;
  risk: number;
  at_risk: boolean;
  p_churn_6m: number;
  clv: number;
  value_at_risk: number;
  top_driver: string | null;
  contract: string;
  internet_service: string;
  payment_method: string;
  tenure: number;
  monthly_charges: number;
  scored_at: string;
}

export interface CustomerPage {
  total: number;
  limit: number;
  offset: number;
  items: CustomerSummary[];
}

export interface CustomerProfile {
  customer_id: string;
  features: Record<string, string | number>;
  churn_observed: number | null;
  model_version: string;
  scored_at: string;
  risk: number;
  at_risk: boolean;
  outlook: Outlook;
  survival_curve: number[];
  drivers: Driver[];
  recommendations: Recommendation[];
}

export interface CustomerFilters {
  risk_min?: number;
  risk_max?: number;
  at_risk?: boolean;
  contract?: ContractType;
  internet_service?: InternetType;
  payment_method?: PaymentType;
  tenure_max?: number;
  batch_id?: string;
}

export interface RiskBin {
  lower: number;
  upper: number;
  n_at_risk: number;
  n_not_at_risk: number;
}

export interface ContractSegment {
  contract: string;
  n: number;
  n_at_risk: number;
  mean_risk: number;
  value_at_risk: number;
}

export interface KMCurve {
  contract: string;
  n: number;
  n_churned: number;
  months: number[];
  survival: number[];
}

export interface Overview {
  n_customers: number;
  n_at_risk: number;
  threshold: number;
  mean_risk: number;
  total_clv: number;
  total_value_at_risk: number;
  at_risk_value_at_risk: number;
  n_labelled: number;
  risk_histogram: RiskBin[];
  segments: ContractSegment[];
  km_by_contract: KMCurve[];
  campaign: { n_eligible: number; n_with_offer: number; full_cost: number };
  model_version: string;
}

export interface ModelInfo {
  model_version: string;
  risk_model: Record<string, unknown> & {
    test_metrics?: Record<string, number>;
    threshold?: number;
    trained_at?: string;
    candidate?: string;
    calibration?: string;
  };
  survival_model: Record<string, unknown> & {
    test_metrics?: Record<string, unknown>;
    trained_at?: string;
    chosen_model?: string;
  };
  business_assumptions: Record<string, unknown>;
}

export interface SelectedOffer {
  customer_id: string;
  action: string;
  cost: number;
  acceptance: number;
  expected_value: number;
}

export interface PolicyResult {
  policy: Policy;
  n_selected: number;
  spent: number;
  expected_saved: number;
  net: number;
  saved_per_unit: number;
}

export interface CatalogueAction {
  name: string;
  group: string;
  description: string;
  cost: { type: string; pct?: number; amount?: number; months?: number };
}

export interface CampaignResponse {
  campaign_id: number | null;
  policy: Policy;
  budget: number;
  n_eligible: number;
  result: PolicyResult;
  solver_status: string | null;
  selected: SelectedOffer[];
  comparison: PolicyResult[];
  assumptions: {
    acceptance: Record<string, number>;
    action_costs: CatalogueAction[];
    currency?: string;
    note?: string;
  };
  model_version: string;
}

export interface BatchAccepted {
  job_id: string;
  status: string;
  n_rows: number;
  status_url: string;
}

export interface BatchStatus {
  id: string;
  status: "queued" | "running" | "done" | "failed";
  filename: string | null;
  n_rows: number;
  n_scored: number;
  error: string | null;
  created_at: string;
  finished_at: string | null;
}

export interface Health {
  status: "ok" | "degraded";
  model_version: string | null;
  database: boolean;
}

export interface TraceStep {
  tool: string;
  arguments: Record<string, unknown>;
  result: unknown;
}

export type AgentEvent =
  | { type: "tool_call"; name: string; arguments: string }
  | { type: "tool_result"; name: string; result: unknown }
  | { type: "answer"; content: string; trace: TraceStep[] }
  | { type: "error"; message: string };

/** One feature's drift test against the training data (GET /monitoring/drift). */
export interface ColumnDrift {
  column: string;
  method: string;
  threshold: number;
  score: number;
  drifted: boolean;
}

export interface DriftSummary {
  n_current: number;
  n_reference: number;
  n_columns: number;
  n_drifted: number;
  share_drifted: number;
  dataset_drift: boolean;
  drift_share_threshold: number;
  columns: ColumnDrift[];
}
