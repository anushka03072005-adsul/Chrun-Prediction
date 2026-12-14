"""Pydantic v2 request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
ContractType = Literal["Month-to-month", "One year", "Two year"]
InternetType = Literal["DSL", "Fiber optic", "No"]
PaymentType = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
Addon = Literal["Yes", "No", "No internet service"]
INTERNET_ADDONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


class CustomerFeatures(BaseModel):
    """The 19 raw Telco features, with the dataset's own names and allowed values."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=10_000)
    TotalCharges: float = Field(ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> CustomerFeatures:
        """Cross-field rules that hold in the dataset."""
        no_internet = self.InternetService == "No"
        for col in INTERNET_ADDONS:
            is_none = getattr(self, col) == "No internet service"
            if no_internet != is_none:
                raise ValueError(
                    f"{col} must be 'No internet service' exactly when InternetService is 'No'"
                )
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError(
                "MultipleLines must be 'No phone service' exactly when PhoneService is 'No'"
            )
        if self.tenure == 0 and self.TotalCharges > 0:
            raise ValueError("a customer with tenure 0 has not been billed: TotalCharges must be 0")
        return self


class ScoreRequest(CustomerFeatures):
    """``POST /score`` body: features plus an optional ID (not stored)."""

    customer_id: str | None = Field(default=None, max_length=64)


class Driver(BaseModel):
    """A SHAP driver: source feature, its value, contribution (log-odds) and direction."""

    feature: str
    value: str
    shap: float
    direction: str


class Outlook(BaseModel):
    """Survival-based outlook from the current tenure."""

    p_churn_3m: float
    p_churn_6m: float
    p_churn_12m: float
    clv: float = Field(description="24-month discounted expected revenue (currency units)")


class RecommendationOut(BaseModel):
    """A retention plan; net value = risk reduction × CLV − cost."""

    model_config = ConfigDict(from_attributes=True)

    rank: int
    action: str
    actions: list[str]
    description: str
    risk_after: float
    risk_reduction: float
    cost: float
    expected_net_value: float


class ScoreResponse(BaseModel):
    """``POST /score`` result."""

    customer_id: str | None
    model_version: str
    risk: float
    at_risk: bool
    threshold: float
    outlook: Outlook
    drivers: list[Driver]
    recommendations: list[RecommendationOut]


class BatchAccepted(BaseModel):
    """``POST /batch`` result."""

    job_id: str
    status: str
    n_rows: int
    status_url: str


class BatchStatus(BaseModel):
    """``GET /batch/{job_id}`` result."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    status: Literal["queued", "running", "done", "failed"]
    filename: str | None
    n_rows: int
    n_scored: int
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class CustomerSummary(BaseModel):
    """A row of ``GET /customers``."""

    customer_id: str
    risk: float
    at_risk: bool
    p_churn_6m: float
    clv: float
    value_at_risk: float
    top_driver: str | None
    contract: str
    internet_service: str
    payment_method: str
    tenure: int
    monthly_charges: float
    scored_at: datetime


class CustomerPage(BaseModel):
    """Paginated ``GET /customers`` result."""

    total: int
    limit: int
    offset: int
    items: list[CustomerSummary]


class CustomerProfile(BaseModel):
    """``GET /customers/{id}`` result."""

    customer_id: str
    features: dict[str, Any]
    churn_observed: int | None
    model_version: str
    scored_at: datetime
    risk: float
    at_risk: bool
    outlook: Outlook
    survival_curve: list[float] = Field(
        description="P(still a customer m months from now), m = 0..24"
    )
    drivers: list[Driver]
    recommendations: list[RecommendationOut]


Policy = Literal["random", "highest_risk", "highest_value_at_risk", "optimiser"]


class CustomerFilters(BaseModel):
    """Segment filters shared by ``GET /customers`` and campaign planning."""

    model_config = ConfigDict(extra="forbid")

    risk_min: float | None = Field(default=None, ge=0, le=1)
    risk_max: float | None = Field(default=None, ge=0, le=1)
    at_risk: bool | None = None
    contract: ContractType | None = None
    internet_service: InternetType | None = None
    payment_method: PaymentType | None = None
    tenure_max: int | None = Field(default=None, ge=0)
    batch_id: str | None = None


class CustomerFilterQuery(CustomerFilters):
    """The same filters read from a query string, next to sort/paging parameters."""

    model_config = ConfigDict(extra="ignore")


class CampaignRequest(BaseModel):
    """``POST /campaigns/plan`` body."""

    model_config = ConfigDict(extra="forbid")

    budget: float = Field(gt=0, description="Campaign budget (currency units)")
    policy: Policy = "optimiser"
    filters: CustomerFilters = Field(default_factory=lambda: CustomerFilters(at_risk=True))
    save: bool = True


class SelectedOffer(BaseModel):
    """One customer chosen by a campaign, with the plan offered."""

    customer_id: str
    action: str
    cost: float
    acceptance: float
    expected_value: float


class PolicyResult(BaseModel):
    """Campaign metrics for one policy at the requested budget."""

    policy: Policy
    n_selected: int
    spent: float
    expected_saved: float
    net: float
    saved_per_unit: float


class CampaignResponse(BaseModel):
    """``POST /campaigns/plan`` result."""

    campaign_id: int | None
    policy: Policy
    budget: float
    n_eligible: int
    result: PolicyResult
    solver_status: str | None
    selected: list[SelectedOffer]
    comparison: list[PolicyResult]
    assumptions: dict[str, Any]
    model_version: str


class ModelInfo(BaseModel):
    """``GET /model/info`` result."""

    model_version: str
    risk_model: dict[str, Any]
    survival_model: dict[str, Any]
    business_assumptions: dict[str, Any]


class RiskBin(BaseModel):
    """Customers whose churn risk falls in [lower, upper)."""

    lower: float
    upper: float
    n_at_risk: int
    n_not_at_risk: int


class ContractSegment(BaseModel):
    """Totals for one contract type."""

    contract: str
    n: int
    n_at_risk: int
    mean_risk: float
    value_at_risk: float


class KMCurve(BaseModel):
    """Kaplan-Meier retention by tenure month, from observed churn labels."""

    contract: str
    n: int
    n_churned: int
    months: list[int]
    survival: list[float]


class CampaignScope(BaseModel):
    """Campaign budget scale: ``full_cost`` = cost of every at-risk customer's best offer."""

    n_eligible: int
    n_with_offer: int
    full_cost: float


class Overview(BaseModel):
    """``GET /overview`` result: portfolio aggregates over the latest scores."""

    n_customers: int
    n_at_risk: int
    threshold: float
    mean_risk: float
    total_clv: float
    total_value_at_risk: float
    at_risk_value_at_risk: float
    n_labelled: int = Field(description="customers with an observed churn label (KM curves)")
    risk_histogram: list[RiskBin]
    segments: list[ContractSegment]
    km_by_contract: list[KMCurve]
    campaign: CampaignScope
    model_version: str


class ColumnDrift(BaseModel):
    """One feature's drift test against the training data."""

    column: str
    method: str
    threshold: float
    score: float = Field(description="p-value (drift if below threshold) or distance (if above)")
    drifted: bool


class DriftSummary(BaseModel):
    """``GET /monitoring/drift`` result."""

    n_current: int
    n_reference: int
    n_columns: int
    n_drifted: int
    share_drifted: float
    dataset_drift: bool
    drift_share_threshold: float
    columns: list[ColumnDrift]


class Health(BaseModel):
    """``GET /health`` result."""

    status: Literal["ok", "degraded"]
    model_version: str | None
    database: bool
