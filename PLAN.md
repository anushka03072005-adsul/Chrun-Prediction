# RetainIQ — Retention Decision Engine: Build Plan

> This file is the single source of truth for the project. Read it fully before writing any code.
> Work **one phase at a time**. At the end of each phase, stop, summarise what was built, show the
> measured results, and wait for my go-ahead before starting the next phase.

---

## 0. Context

I am rebuilding my old customer-churn notebook (`legacy/chrun_prediction_project.ipynb`) into a
production-grade ML system. The old notebook trained a classifier on the IBM Telco Customer Churn
dataset (7,043 rows, 21 columns) and stopped at "will this customer churn: yes/no".

The new project goes further and answers the questions a retention team actually asks:

| Layer  | Question                                   | Technique                                         |
|--------|--------------------------------------------|---------------------------------------------------|
| Risk   | **Who** will churn?                        | Calibrated, leak-free gradient boosting           |
| Timing | **When** will they churn?                  | Survival analysis (Cox PH, Random Survival Forest)|
| Action | **What change** would keep them?           | Actionable counterfactuals + SHAP                 |
| Budget | **Who is worth saving** with a fixed budget?| Multiple-choice knapsack optimisation (OR-Tools)  |
| Agent  | Ask all of the above in plain English      | Tool-calling LLM agent (Groq)                     |

### Known bugs in the legacy notebook — do NOT repeat them
1. **SMOTE leakage:** SMOTE was applied before `cross_val_score`, so synthetic samples built from
   validation rows leaked into training folds (CV 84% vs real test 77.5%). Resampling must live
   *inside* the CV pipeline.
2. **`customerID` used as a feature:** cells were run out of order and the final model was trained on
   20 features including the label-encoded ID. IDs must never be features.
3. **Accuracy as the main metric** on a 73.5% / 26.5% imbalanced target. The always-"No" baseline
   already scores 73.5%.
4. **`XGBRFClassifier`** (XGBoost random-forest mode) was used instead of `XGBClassifier`.
5. **LabelEncoder on nominal features** (implies a false order). Use one-hot or native categoricals.
6. **`TotalCharges` blanks imputed with the median** — those 11 rows have `tenure == 0`, so the
   correct value is `0`.
7. Encoders were fit on the full dataset before the split.

---

## 1. Ground rules for the coding agent

- **Never invent numbers.** Every metric in docs, README, or UI must come from an actual run. If a
  number is not measured yet, write `TBD`.
- **Business assumptions** (offer costs, acceptance rates, discount levels) live in
  `configs/business.yaml`, are clearly labelled as assumptions in the UI and README, and are
  covered by a sensitivity analysis. Never present them as real data.
- Fixed random seeds everywhere (`seed: 42` in config). Results must be reproducible.
- No notebooks in `src/`. Notebooks are allowed only in `notebooks/` for exploration.
- Type hints on all functions; docstrings on public functions.
- Write tests alongside code, not after.
- Ask me before: adding a major dependency not listed here, changing the dataset, or changing the
  architecture.
- Keep commits small and descriptive (one logical change per commit).

---

## 2. Tech stack

**ML / Data:** Python 3.11, pandas, scikit-learn, imbalanced-learn, LightGBM, XGBoost, Optuna,
SHAP, lifelines, scikit-survival, DiCE (`dice-ml`), OR-Tools, MLflow, pandera, Evidently
**Backend:** FastAPI, Pydantic v2, SQLAlchemy 2 + Alembic, PostgreSQL, Celery + Redis
**AI agent:** Groq LLM API with tool calling
**Frontend:** React + TypeScript + Vite + Tailwind, Recharts
**Infra:** Docker, Docker Compose, GitHub Actions, Azure VM
**Quality:** pytest, ruff, mypy, pre-commit

---

## 3. Target repository structure

```
retainiq/
├── PLAN.md                  # this file
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── .github/workflows/ci.yml
├── configs/
│   ├── model.yaml           # features, CV, tuning, seed
│   └── business.yaml        # offer costs, acceptance rates, budget defaults (ASSUMPTIONS)
├── data/
│   ├── raw/                 # WA_Fn-UseC_-Telco-Customer-Churn.csv (git-ignored)
│   └── processed/
├── legacy/                  # old notebook, kept for reference only
├── notebooks/               # exploration only
├── src/retainiq/
│   ├── data/                # loading, cleaning, pandera schemas, splits
│   ├── features/            # ColumnTransformer, engineered features
│   ├── models/              # risk model training, calibration, evaluation
│   ├── survival/            # Cox PH, RSF, CLV estimation
│   ├── actions/             # counterfactuals, SHAP, action catalogue
│   ├── optimize/            # budget optimiser + policy back-test
│   ├── agent/               # LLM agent + tool definitions
│   ├── monitoring/          # drift reports
│   └── cli.py               # `retainiq train`, `retainiq evaluate`, etc.
├── backend/app/             # FastAPI app, routers, db models, Celery tasks
├── frontend/                # React + TS dashboard
├── reports/                 # generated metrics, plots, model cards
└── tests/
```

---

## 4. Phases

Each phase lists **tasks** and **acceptance criteria**. A phase is done only when every acceptance
criterion is met.

### Phase 1 — Foundation and leak-free risk model

**Tasks**
1. Scaffold the repo per Section 3: `pyproject.toml`, ruff, mypy, pre-commit, pytest, `.gitignore`.
2. `data/`: load the CSV; clean it (`TotalCharges` → numeric, blanks with `tenure == 0` → 0; drop
   `customerID` from features but keep it as an index); map `Churn` to 0/1. Add a pandera schema.
3. Stratified train/test split (80/20, seed from config). Save the split indices so every later
   phase uses the **same** test set.
4. `features/`: `ColumnTransformer` — one-hot for nominal, scaling for numeric. Engineered
   features (justify each in a comment), e.g. number of add-on services, charges per tenure month,
   contract-length ordinal.
5. `models/`: one `imblearn.Pipeline` (preprocess → optional resampler → model). Compare with
   stratified 5-fold CV:
   - Dummy (majority class) baseline
   - Logistic Regression (`class_weight="balanced"`)
   - Random Forest
   - XGBoost (`XGBClassifier`) and LightGBM
   - For tree models, compare `class_weight`/`scale_pos_weight` against SMOTE-inside-pipeline.
6. Optuna tuning (≥ 50 trials) for the top 2 models, optimising PR-AUC.
7. Calibrate the best model (isotonic or sigmoid via `CalibratedClassifierCV`), compare Brier score
   before and after.
8. Pick the decision threshold from a cost function in `configs/business.yaml`
   (cost of missed churner vs. cost of an unnecessary offer). Also report recall at that threshold.
9. Log every run to MLflow (params, metrics, artefacts). Save the final pipeline with `joblib`.
10. CLI: `retainiq train`, `retainiq evaluate`.

**Acceptance criteria**
- No preprocessing or resampling is fitted outside CV folds (add a test that asserts the pipeline
  object is what gets passed to `cross_val_score`).
- `customerID` is not in the model's feature list (test).
- `reports/phase1_metrics.md` contains a table: model × {PR-AUC, ROC-AUC, F1, recall, precision,
  Brier} as mean ± std over folds, plus held-out test results for the final model.
- Calibration curve and PR curve saved as PNGs in `reports/`.
- `pytest` passes; `ruff` and `mypy` are clean.

---

### Phase 2 — Timing: survival analysis and customer value

**Tasks**
1. Treat `tenure` as duration and `Churn` as the event.
2. Kaplan-Meier curves overall and by contract type (EDA plot).
3. Fit Cox Proportional Hazards (`lifelines`) — check the proportional-hazards assumption and
   report which covariates violate it. Fit a Random Survival Forest (`scikit-survival`).
4. Evaluate on the shared test set with concordance index and integrated Brier score.
5. For each customer: survival curve, probability of churning within the next 3 / 6 / 12 months
   (conditional on current tenure).
6. Expected remaining value (CLV): sum over a 24-month horizon of
   `MonthlyCharges × P(still active at month t)`, with an optional monthly discount rate from config.

**Acceptance criteria**
- `reports/phase2_metrics.md` with C-index and integrated Brier score for both models.
- A function `customer_outlook(customer_id) -> {p_churn_3m, p_churn_6m, p_churn_12m, clv}` with tests.
- Plots: KM by contract, example survival curves for 3 customers.

---

### Phase 3 — Next-best-action: counterfactuals + SHAP

**Tasks**
1. SHAP (TreeExplainer) for global importance and per-customer explanations; save a global summary plot.
2. Define the **action catalogue** in `configs/business.yaml`. Only features the company can
   change are actionable, e.g.:
   - Contract: Month-to-month → One year / Two year (cost = discount amount)
   - Add TechSupport / OnlineSecurity free for N months (cost)
   - PaymentMethod: Electronic check → automatic (small incentive cost)
   - MonthlyCharges discount of X% (cost)
   Immutable features (gender, SeniorCitizen, Partner, Dependents, tenure) are locked.
3. Generate counterfactuals with DiCE restricted to the action catalogue, **plus** a simple
   exhaustive search over catalogue combinations (catalogue is small) as a sanity check.
4. For each customer, produce the top 3 actions ranked by
   `(risk_before − risk_after) × CLV − action_cost`.

**Acceptance criteria**
- A function `recommend_actions(customer_id, k=3)` returning action, new risk, cost, expected net
  value — with tests proving locked features never change.
- `reports/phase3_examples.md` showing 5 real customers with explanation + recommended actions.

---

### Phase 4 — Budget optimiser and policy back-test

**Tasks**
1. Formulate a **multiple-choice knapsack**: each at-risk customer can receive at most one action
   (or none); each action has cost and expected value saved
   (`risk_reduction × CLV × acceptance_rate`); total cost ≤ budget. Solve with OR-Tools CP-SAT.
2. Back-test on the shared test set, comparing four targeting policies at several budgets:
   - Random targeting
   - Highest churn risk first
   - Highest value-at-risk first (`risk × CLV`)
   - Optimiser
3. Metric: expected revenue saved, and revenue saved per ₹ spent.
4. Sensitivity analysis: vary acceptance rate and offer costs (±50%) and show whether the
   optimiser's advantage holds.

**Acceptance criteria**
- `reports/phase4_backtest.md` with a table and a chart (budget on x-axis, revenue saved on y-axis,
  one line per policy) and the sensitivity results.
- The README states clearly that results depend on the assumptions in `business.yaml`.
- Optimiser has unit tests on a tiny hand-solvable instance.

---

### Phase 5 — Backend API and data layer

**Tasks**
1. FastAPI app with Pydantic v2 schemas. PostgreSQL via SQLAlchemy + Alembic. Tables:
   `customers`, `scores` (risk, survival outlook, CLV, model_version, scored_at),
   `recommendations`, `campaigns` (budget, policy, selected customers, expected value).
2. Endpoints:
   - `POST /score` — single customer JSON → risk, outlook, top actions, SHAP drivers
   - `POST /batch` — CSV upload → Celery job → status endpoint → results stored in Postgres
   - `GET /customers?risk_min=&contract=&...` — filter/paginate scored customers
   - `GET /customers/{id}` — full profile
   - `POST /campaigns/plan` — budget + policy → optimiser result
   - `GET /model/info` — model version, training date, metrics
3. Load the model once at startup; versioned by MLflow run ID.
4. Input validation errors return clear 422 messages; request-ID logging.

**Acceptance criteria**
- pytest API tests against a real Postgres + Redis (docker-compose test profile).
- OpenAPI docs render at `/docs`.

---

### Phase 6 — Retention analyst agent (AI layer)

**Tasks**
1. Tool-calling agent using the Groq API. Tools:
   - `query_customers(filters)` — **read-only**, parameterised queries only (no raw SQL from the LLM)
   - `explain_customer(customer_id)`
   - `recommend_actions(customer_id)`
   - `plan_campaign(budget, segment_filters)`
   - `get_model_info()`
2. System prompt rule: every number in an answer must come from a tool result; if the tools can't
   answer, say so.
3. Return the tool-call trace with every answer so the UI can show it.
4. `POST /agent/chat` endpoint with streaming (SSE).
5. A small eval set (≥ 20 questions with expected tool calls) and a script that reports
   tool-selection accuracy.

**Acceptance criteria**
- Agent cannot write to the database (test).
- Eval script results saved to `reports/phase6_agent_eval.md`.

---

### Phase 7 — Frontend dashboard

**Pages**
1. **Overview:** churn-risk distribution, value at risk, KM curve by contract, model info card.
2. **At-risk customers:** sortable/filterable table (risk, 6-month churn prob, CLV, top driver).
3. **Customer detail:** survival curve, SHAP waterfall/bar, recommended-action cards
   (risk before → after, cost, net value).
4. **Campaign planner:** budget slider + policy selector → selected customers, total cost,
   expected revenue saved, comparison against other policies. Assumptions panel showing
   `business.yaml` values.
5. **Ask RetainIQ:** chat with the agent, collapsible tool-call trace under each answer.
6. **Batch scoring:** CSV upload with job progress.

Light/dark theme, responsive, loading and error states everywhere.

**Acceptance criteria**
- All pages work against the live backend in docker-compose.
- No hard-coded metrics in the frontend — everything comes from the API.

---

### Phase 8 — MLOps, CI, deployment

**Tasks**
1. GitHub Actions: lint (ruff), type-check (mypy), tests (with Postgres + Redis services),
   frontend build.
2. **Model quality gate:** CI job that retrains on a fixed seed and fails if test PR-AUC drops more
   than 0.01 below the value recorded in `reports/baseline_metrics.json`.
3. Evidently drift report: compare an uploaded batch with the training distribution; expose
   `GET /monitoring/drift` and link it from the dashboard.
4. Model card in `reports/model_card.md` (data, intended use, metrics, limitations, assumptions).
5. Docker Compose production profile (Nginx reverse proxy, backend, worker, Postgres, Redis,
   frontend build) and deploy to an Azure VM. HTTPS if a domain is available.
6. README: problem statement, architecture diagram, results tables (real numbers only), how to
   run locally, screenshots, live demo link.

**Acceptance criteria**
- CI is green on `main`.
- Live demo reachable; `/health` endpoint returns model version.

---

## 5. Definition of done (whole project)

- Every number in README / resume comes from `reports/`.
- `docker compose up` brings the full stack up locally with one command.
- A new reader can understand the project from the README in under 5 minutes.

## 6. Resume bullets (fill numbers from reports only after Phase 8)

- Built RetainIQ, a retention decision engine combining calibrated churn models (PR-AUC __),
  survival analysis (C-index __) and actionable counterfactuals to recommend the lowest-cost
  intervention per customer.
- Formulated campaign targeting as a budget-constrained knapsack (OR-Tools); back-testing showed
  __% more revenue saved per ₹ than risk-ranked targeting.
- Built a tool-calling LLM agent that answers retention questions using only SQL, SHAP and
  optimiser outputs; shipped with FastAPI, React + TS, Celery, Docker, GitHub Actions CI and Azure.
