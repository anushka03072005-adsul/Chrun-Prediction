# Model card — RetainIQ

Every number below is copied from a generated report in `reports/` (named next to it). Nothing is
estimated by hand. Money is in the dataset's currency units (the scale of `MonthlyCharges`).

## What the system does

RetainIQ supports retention decisions for a subscription (telecom) business:

1. **Risk** — probability that a customer churns (calibrated classifier).
2. **Timing and value** — survival curve from the customer's current tenure, churn probability
   within 3 / 6 / 12 months, and 24-month customer lifetime value (CLV).
3. **Next-best action** — which retention offer from a fixed catalogue has the highest expected
   net value for this customer, with SHAP explanations of the risk.
4. **Budget** — which customers to contact, with which offer, under a campaign budget.

## Intended use

- Ranking and prioritising customers for retention outreach by an analyst, who makes the final
  decision.
- Comparing targeting policies under explicit, editable business assumptions.

**Not intended for:** automated decisions about individual customers without human review;
pricing or credit decisions; any use on customers from a different market or product without
re-validation; treating recommended actions as proven causal effects.

## Data

- IBM Telco Customer Churn (public, 7,043 customers, 21 columns), one snapshot.
- Stratified 80/20 split with seed 42, saved in `data/processed/split_indices.json`: train 5,634
  (churn rate 0.265), held-out test 1,409 (churn rate 0.265). *(phase1_metrics.md)*
- `customerID` is used only as an index. The 11 customers with tenure 0 have `TotalCharges` set to 0.
- No retention campaigns, offers or their outcomes are in the data.

## Risk model *(phase1_metrics.md)*

Tuned XGBoost with class weights (`scale_pos_weight` 2.769) and isotonic calibration. It was
chosen among logistic regression, random forest, XGBoost and LightGBM (class weights or SMOTE)
by 5-fold cross-validated PR-AUC, with all preprocessing fitted inside each fold. The model has
49 encoded input features.

| Held-out test set | Value |
|---|---|
| PR-AUC | 0.663 (majority-class baseline 0.265) |
| ROC-AUC | 0.849 |
| Brier score | 0.135 (uncalibrated 0.161) |
| Recall / precision at the cost-based threshold 0.17 | 0.880 / 0.464 |

The threshold of 0.17 minimises expected cost on out-of-fold training predictions. It assumes a
missed churner costs 5,000 and an unnecessary offer costs 800. These are assumptions, and only
their ratio matters.

**Quality gate:** CI retrains with seed 42 and fails if test PR-AUC falls more than 0.01 below
`reports/baseline_metrics.json` (0.6627).

## Survival model and CLV *(phase2_metrics.md)*

Cox proportional hazards, with duration = tenure and event = churn. It was chosen over a random
survival forest by cross-validated integrated Brier score. Its covariates exclude tenure and
`TotalCharges`, which would leak the duration.

| Held-out test set | C-index (Harrell) | Integrated Brier |
|---|---|---|
| Kaplan–Meier (no covariates) | — | 0.183 |
| **Cox PH** | **0.855** | **0.084** |
| Random survival forest | 0.838 | 0.096 |

CLV is 24-month expected revenue: the survival curve × monthly charge, discounted at 1% a month.
The discount rate is an assumption.

## Actions and budget *(phase3_examples.md, phase4_backtest.md)*

- Seven catalogue actions (contract upgrades, free add-ons, payment switch, discounts). Their
  costs are **assumptions** in `configs/business.yaml`.
- Expected net value = (risk before − risk after) × CLV − cost. "Risk after" is the model's
  prediction with the changed features; it is an association, not a measured causal effect.
- Back-test on the 709 at-risk test customers: the knapsack optimiser's expected revenue saved
  compared with the best ranking heuristic is

  | Budget (share of the full cost, 18,253) | Optimiser | Best heuristic |
  |---|---|---|
  | 913 (5%) | 5,457 | 2,783 |
  | 3,651 (20%) | 15,307 | 9,893 |
  | 9,126 (50%) | 27,658 | 22,239 |

  These are **model-based expectations** that depend on the assumed acceptance rates (contract
  20%, tech support 40%, online security 40%, payment 35%, discount 45%).

## AI analyst *(phase6_agent_eval.md)*

A tool-calling LLM (Groq, `openai/gpt-oss-120b`) answers questions using five read-only tools.
On 22 evaluation questions (run 2) it chose the right tools 22 out of 22 times, and every number in
all 22 answers traced to a tool result. 22 questions is a small set: this shows the agent works
as designed, not that it never fails.

## Limitations

- **One public snapshot.** The data has no time dimension, so there is no out-of-time
  validation. Performance on a real, changing customer base is unknown. The drift report
  (`GET /monitoring/drift`) compares new batches with the training data, but labels are needed
  to measure accuracy again.
- **The two models answer different questions and can disagree.** The classifier gives the
  probability that the customer is a churner in this snapshot. The survival model gives the
  probability of churning within the next months, conditional on having stayed until now. For
  some short-tenure, month-to-month customers the first is high while the second is low. The
  dashboard labels which model each number comes from.
- **Proportional hazards is violated** for 9 of 21 Cox covariates (Schoenfeld test, p < 0.05;
  phase2_metrics.md). The Cox model was still the best on held-out data, but its hazard ratios
  should not be read as constant effects over tenure.
- **Recommendations are not causal.** The model was trained on observational data. A customer who
  switches to a two-year contract may differ from one who was offered it. Validate with an A/B
  test before acting at scale.
- **The business numbers are placeholders.** Offer costs, acceptance rates, decision costs and
  the discount rate are illustrative. Every money result changes if they change.
- **Fairness.** Gender, age (`SeniorCitizen`), `Partner` and `Dependents` are model inputs but are
  locked: no action changes them. Error rates by group have not been audited. Do that before
  real use.

## Reproducibility

- Seed 42 throughout. The split indices are committed. Library versions are pinned in
  `backend/constraints.txt` (used by CI and the API image).
- `retainiq fetch-data` downloads the dataset and checks it against a recorded SHA-256 checksum.
  `retainiq train`, `survival`, `actions` and `backtest` regenerate every report. Runs are tracked
  in MLflow.
