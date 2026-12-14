"""Command-line interface: ``retainiq train`` and ``retainiq evaluate``."""

from __future__ import annotations

import argparse
import json
import logging
import warnings


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``retainiq`` console script."""
    parser = argparse.ArgumentParser(prog="retainiq", description="RetainIQ command line")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="Train, tune, calibrate and save the risk model")
    p_train.add_argument(
        "--n-trials", type=int, default=None, help="Override tuning.n_trials in configs/model.yaml"
    )
    p_eval = sub.add_parser("evaluate", help="Score the saved model on the held-out test set")
    p_eval.add_argument("--json", action="store_true", help="Print raw JSON")
    sub.add_parser("survival", help="Fit/evaluate survival models (Phase 2) and write reports")
    p_out = sub.add_parser("outlook", help="Churn outlook and CLV for one customer")
    p_out.add_argument("customer_id")
    sub.add_parser("actions", help="Phase 3: SHAP, recommendations, DiCE check, report")
    p_rec = sub.add_parser("recommend", help="Top retention actions for one customer")
    p_rec.add_argument("customer_id")
    p_rec.add_argument("-k", type=int, default=3)
    sub.add_parser("backtest", help="Phase 4: budget optimiser vs targeting policies")
    sub.add_parser("fetch-data", help="Download the raw dataset (checksum-verified)")
    sub.add_parser("gate", help="Fail if test PR-AUC fell below the recorded baseline")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    if args.command == "fetch-data":
        from retainiq.data.download import fetch_raw

        print(f"Dataset ready: {fetch_raw()}")
        return 0
    if args.command == "gate":
        from retainiq.models.gate import run_gate

        passed, message = run_gate()
        print(message)
        return 0 if passed else 1

    from retainiq.models.report import format_eval
    from retainiq.models.train import evaluate, train

    if args.command == "train":
        res = train(n_trials=args.n_trials)
        print(
            f"Final model: {res.final['candidate']} ({res.final['calibration']}), "
            f"threshold {res.final['threshold']:.2f}"
        )
        print("Report written to reports/phase1_metrics.md")
        return 0
    if args.command == "survival":
        from retainiq.survival.train import train_survival

        res_s = train_survival()
        print(f"Chosen survival model: {res_s['chosen_model']}")
        print("Report written to reports/phase2_metrics.md")
        return 0
    if args.command == "outlook":
        from retainiq.survival.outlook import customer_outlook

        print(json.dumps(customer_outlook(args.customer_id), indent=2))
        return 0
    if args.command == "actions":
        from retainiq.actions.run import run_actions

        res_a = run_actions()
        print(f"DiCE check: {res_a['dice_check']}")
        print("Report written to reports/phase3_examples.md")
        return 0
    if args.command == "recommend":
        from retainiq.actions.recommend import recommend_actions

        print(json.dumps(recommend_actions(args.customer_id, args.k), indent=2))
        return 0
    if args.command == "backtest":
        from retainiq.optimize.backtest import run_backtest

        res_b = run_backtest()
        print(f"Back-test done: {res_b['setup']['n_at_risk']} at-risk customers")
        print("Report written to reports/phase4_backtest.md")
        return 0
    res_eval = evaluate()
    print(json.dumps(res_eval, indent=2) if args.json else format_eval(res_eval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
