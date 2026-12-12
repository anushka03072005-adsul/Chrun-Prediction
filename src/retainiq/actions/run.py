"""Phase 3 runner: SHAP, recommendations for example customers, DiCE sanity check, report."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import mlflow
import pandas as pd

from retainiq.actions.counterfactual import CatalogueDice, compare_with_exhaustive
from retainiq.actions.explain import RiskExplainer
from retainiq.actions.plots import plot_shap_beeswarm, plot_shap_importance
from retainiq.actions.recommend import default_engine
from retainiq.actions.report import write_phase3_report
from retainiq.config import load_business_config, load_model_config, resolve
from retainiq.data.load import load_clean
from retainiq.data.split import apply_split, load_or_create_split
from retainiq.models.train import setup_mlflow

log = logging.getLogger(__name__)

N_EXAMPLES = 5
N_DICE_CHECK = 10  # high-risk customers added to the 5 examples; DiCE is slow and memory-heavy


def run_actions() -> dict[str, Any]:
    """Run Phase 3 and write ``reports/phase3_examples.md``."""
    cfg = load_model_config()
    biz = load_business_config()
    seed = int(cfg["seed"])
    reports = resolve(cfg["artifacts"]["reports_dir"])
    df = load_clean(resolve(cfg["data"]["raw_path"]))
    split = load_or_create_split(
        df, resolve(cfg["data"]["split_path"]), float(cfg["data"]["test_size"]), seed
    )
    train_df, test_df = apply_split(df, split)
    engine = default_engine()
    X_test = engine.features.loc[test_df.index]

    setup_mlflow(cfg["artifacts"])
    with mlflow.start_run(run_name="phase3_actions") as run:
        # 1. Global SHAP on the test set.
        explainer = RiskExplainer(engine.risk_model, list(cfg["features"]["nominal"]))
        shap_df = explainer.shap_values(X_test)
        importance = explainer.grouped(shap_df).abs().mean().sort_values(ascending=False)
        imp_png = reports / "phase3_shap_importance.png"
        bee_png = reports / "phase3_shap_summary.png"
        plot_shap_importance(importance, imp_png)
        plot_shap_beeswarm(shap_df.to_numpy(), explainer.transformed(X_test), bee_png)

        # 2. Best plan for every test customer (exhaustive search).
        risk = pd.Series(engine.risk(X_test), index=X_test.index)
        best_rows = []
        for cid in X_test.index:
            recs = engine.recommend(cid, k=1)
            if recs:
                best_rows.append({"customer_id": cid, **recs[0]})
        best = pd.DataFrame(best_rows).set_index("customer_id")
        positive = best[best["expected_net_value"] > 0]

        # 3. Example customers: highest value at risk (risk x CLV) in the test set.
        var = (risk * engine.clv.loc[X_test.index]).sort_values(ascending=False)
        examples: list[dict[str, Any]] = []
        for cid in var.index[:N_EXAMPLES]:
            row = X_test.loc[cid]
            examples.append(
                {
                    "customer_id": cid,
                    "profile": {
                        k: (float(row[k]) if k in ("MonthlyCharges",) else str(row[k]))
                        for k in (
                            "tenure",
                            "Contract",
                            "InternetService",
                            "PaymentMethod",
                            "TechSupport",
                            "OnlineSecurity",
                            "MonthlyCharges",
                        )
                    },
                    "risk": float(risk.loc[cid]),
                    "clv": float(engine.clv.loc[cid]),
                    "drivers": explainer.explain_row(X_test.loc[[cid]], top=5),
                    "recommendations": engine.recommend(cid, k=3),
                }
            )

        # 4. DiCE vs exhaustive sanity check on high-risk test customers.
        dice = CatalogueDice(engine, train_df, seed)
        high = risk[risk >= 0.5].sort_values(ascending=False).index[:N_DICE_CHECK]
        check_ids = list(dict.fromkeys([e["customer_id"] for e in examples] + list(high)))
        check = compare_with_exhaustive(dice, check_ids).set_index("customer_id")
        for e in examples:
            c = check.loc[e["customer_id"]]
            e["dice"] = {
                "n_counterfactuals": int(c["dice_n_cfs"]),
                "best_plan": c["dice_best"],
                "net_value": None if pd.isna(c["dice_net"]) else float(c["dice_net"]),
                "same_as_exhaustive": bool(c["same_plan"]),
            }
        found = check[check["dice_n_cfs"] > 0]
        dice_summary = {
            "n_customers": int(len(check)),
            "n_with_counterfactuals": int(len(found)),
            "locked_unchanged_share": float(check["locked_unchanged"].mean()),
            "same_plan_share": float(found["same_plan"].mean()) if len(found) else 0.0,
            "dice_never_beats_exhaustive": bool(
                (found["dice_net"].fillna(-1e18) <= found["exhaustive_net"] + 1e-9).all()
            ),
            "mean_share_of_optimum": float((found["dice_net"] / found["exhaustive_net"]).mean())
            if len(found)
            else 0.0,
            "mean_gap": float((found["exhaustive_net"] - found["dice_net"]).mean())
            if len(found)
            else 0.0,
        }

        result: dict[str, Any] = {
            "global_importance": {k: float(v) for k, v in importance.items()},
            "test_summary": {
                "n_customers": int(len(X_test)),
                "n_positive_net_value": int(len(positive)),
                "mean_best_net_value_positive": float(positive["expected_net_value"].mean())
                if len(positive)
                else 0.0,
                "best_action_counts": positive["action"].value_counts().head(10).to_dict(),
            },
            "examples": examples,
            "dice_check": dice_summary,
            "dice_rows": check.reset_index().to_dict(orient="records"),
            "catalogue": biz["actions"]["catalogue"],
            "locked_features": biz["actions"]["locked_features"],
            "mlflow_run_id": run.info.run_id,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        out_json = reports / "phase3_examples.json"
        out_json.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        out_md = write_phase3_report(result, reports / "phase3_examples.md")
        mlflow.log_metric("dice_same_plan_share", dice_summary["same_plan_share"])
        mlflow.log_metric("test_n_positive_net_value", len(positive))
        for p in (imp_png, bee_png, out_json, out_md):
            mlflow.log_artifact(str(p))
    return result
