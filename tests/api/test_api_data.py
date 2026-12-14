"""Batch scoring through Celery, customer queries and campaign planning."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from tests.api.conftest import seed

pytestmark = pytest.mark.api


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def test_batch_end_to_end(client: Any, worker: None, raw_csv: pd.DataFrame) -> None:
    sample = raw_csv.iloc[10:16]
    r = client.post("/batch", files={"file": ("sample.csv", _csv(sample), "text/csv")})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["n_rows"] == 6 and job["status_url"] == f"/batch/{job['job_id']}"
    deadline = time.monotonic() + 180
    status: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status = client.get(job["status_url"]).json()
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.5)
    assert status["status"] == "done", status
    assert status["n_scored"] == 6 and status["finished_at"]

    page = client.get("/customers", params={"batch_id": job["job_id"], "limit": 10}).json()
    assert page["total"] == 6
    var = [c["value_at_risk"] for c in page["items"]]
    assert var == sorted(var, reverse=True)
    cid = page["items"][0]["customer_id"]
    profile = client.get(f"/customers/{cid}").json()
    assert len(profile["survival_curve"]) == 25 and profile["survival_curve"][0] == 1.0
    expected_label = int(sample.set_index("customerID").loc[cid, "Churn"] == "Yes")
    assert profile["churn_observed"] == expected_label
    assert len(profile["recommendations"]) <= 3
    with create_engine(client.app.state.settings.database_url).connect() as conn:
        payload = conn.execute(
            text("SELECT payload FROM batch_jobs WHERE id = :id"), {"id": job["job_id"]}
        ).scalar()
    assert payload is None  # uploaded CSV is not kept after scoring


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda d: d.drop(columns=["Contract"]), "missing columns: Contract"),
        (lambda d: d.assign(extra=1), "unexpected columns: extra"),
        (lambda d: pd.concat([d, d.head(1)]), "unique"),
        (lambda d: d.assign(Contract="Weekly"), "invalid values"),
        (lambda d: d.iloc[0:0], "no rows"),
    ],
)
def test_batch_rejects_bad_csv(
    client: Any, raw_csv: pd.DataFrame, mutate: Any, fragment: str
) -> None:
    bad = mutate(raw_csv.head(3).copy())
    r = client.post("/batch", files={"file": ("bad.csv", _csv(bad), "text/csv")})
    assert r.status_code == 422
    assert fragment in r.json()["detail"]


def test_batch_status_unknown(client: Any) -> None:
    assert client.get("/batch/does-not-exist").status_code == 404


def test_customer_filters_sorting_pagination(
    client: Any, service: Any, raw_csv: pd.DataFrame
) -> None:
    ids = seed(client.app.state.settings.database_url, service, raw_csv, 40)
    allp = client.get("/customers", params={"limit": 500}).json()
    assert allp["total"] == 40 and {c["customer_id"] for c in allp["items"]} == set(ids)

    m2m = client.get("/customers", params={"contract": "Month-to-month", "limit": 500}).json()
    assert m2m["total"] == sum(c["contract"] == "Month-to-month" for c in allp["items"])
    assert all(c["contract"] == "Month-to-month" for c in m2m["items"])

    hi = client.get("/customers", params={"risk_min": 0.5, "limit": 500}).json()
    assert all(c["risk"] >= 0.5 for c in hi["items"])
    at = client.get("/customers", params={"at_risk": True, "limit": 500}).json()
    assert at["total"] == sum(c["at_risk"] for c in allp["items"])

    p1 = client.get("/customers", params={"sort": "risk", "order": "asc", "limit": 15}).json()
    p2 = client.get(
        "/customers", params={"sort": "risk", "order": "asc", "limit": 15, "offset": 15}
    ).json()
    risks = [c["risk"] for c in p1["items"] + p2["items"]]
    assert risks == sorted(risks) and len(risks) == 30
    assert not {c["customer_id"] for c in p1["items"]} & {c["customer_id"] for c in p2["items"]}

    assert client.get("/customers", params={"sort": "bogus"}).status_code == 422
    assert client.get("/customers", params={"limit": 0}).status_code == 422
    assert client.get("/customers/NOPE-0000").status_code == 404


def test_campaign_plan(client: Any, service: Any, raw_csv: pd.DataFrame) -> None:
    seed(client.app.state.settings.database_url, service, raw_csv, 120)
    r = client.post("/campaigns/plan", json={"budget": 150.0})
    assert r.status_code == 200, r.text
    body = r.json()
    res = body["result"]
    assert body["policy"] == "optimiser" and res["spent"] <= 150.0 + 1e-6
    assert res["n_selected"] == len(body["selected"]) > 0
    assert sum(o["expected_value"] for o in body["selected"]) == pytest.approx(
        res["expected_saved"]
    )
    assert len({o["customer_id"] for o in body["selected"]}) == res["n_selected"]
    by_policy = {c["policy"]: c for c in body["comparison"]}
    assert set(by_policy) == {"random", "highest_risk", "highest_value_at_risk", "optimiser"}
    best_heuristic = max(by_policy[p]["expected_saved"] for p in by_policy if p != "optimiser")
    assert by_policy["optimiser"]["expected_saved"] >= best_heuristic - 1e-6
    assert body["assumptions"]["acceptance"] and body["campaign_id"] is not None

    eligible = client.get("/customers", params={"at_risk": True, "limit": 500}).json()
    assert body["n_eligible"] == eligible["total"]
    at_risk_ids = {c["customer_id"] for c in eligible["items"]}
    assert {o["customer_id"] for o in body["selected"]} <= at_risk_ids

    with create_engine(client.app.state.settings.database_url).connect() as conn:
        n, saved = conn.execute(
            text("SELECT n_selected, expected_saved FROM campaigns WHERE id = :i"),
            {"i": body["campaign_id"]},
        ).one()
    assert n == res["n_selected"] and saved == pytest.approx(res["expected_saved"])

    hr = client.post(
        "/campaigns/plan", json={"budget": 150.0, "policy": "highest_risk", "save": False}
    ).json()
    assert hr["campaign_id"] is None and hr["result"] == by_policy["highest_risk"]

    assert client.post("/campaigns/plan", json={"budget": 0}).status_code == 422
    assert client.post("/campaigns/plan", json={"budget": 10, "policy": "x"}).status_code == 422


def test_migrations_match_models(db_url: str) -> None:
    """``alembic check``: the migrations create exactly the tables the ORM models describe."""
    from alembic import command
    from alembic.config import Config

    from tests.api.conftest import BACKEND

    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.check(cfg)


def test_customer_filter_rejects_unknown_category(client: Any) -> None:
    r = client.get("/customers", params={"contract": "Weekly"})
    assert r.status_code == 422 and r.json()["detail"][0]["field"] == "contract"


def test_overview_matches_customer_list(client: Any, service: Any, raw_csv: pd.DataFrame) -> None:
    seed(client.app.state.settings.database_url, service, raw_csv, 40)
    items = client.get("/customers", params={"limit": 500}).json()["items"]
    ov = client.get("/overview").json()
    assert ov["n_customers"] == 40 and ov["n_labelled"] == 40
    assert ov["n_at_risk"] == sum(c["at_risk"] for c in items)
    assert abs(ov["total_value_at_risk"] - sum(c["value_at_risk"] for c in items)) < 1e-6
    assert sum(b["n_at_risk"] + b["n_not_at_risk"] for b in ov["risk_histogram"]) == 40
    assert sum(s["n"] for s in ov["segments"]) == 40
    assert sum(k["n"] for k in ov["km_by_contract"]) == 40
    assert ov["campaign"]["n_eligible"] == ov["n_at_risk"]
    assert ov["campaign"]["full_cost"] >= 0
    m2m = client.get("/overview", params={"contract": "Month-to-month"}).json()
    assert [s["contract"] for s in m2m["segments"]] in ([], ["Month-to-month"])


@pytest.mark.slow
def test_drift_summary_and_report(client: Any, service: Any, raw_csv: pd.DataFrame) -> None:
    pytest.importorskip("evidently")
    seed(client.app.state.settings.database_url, service, raw_csv, 20)
    assert client.get("/monitoring/drift").status_code == 422  # too few customers
    seed(client.app.state.settings.database_url, service, raw_csv, 120)
    r = client.get("/monitoring/drift")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_current"] == 120 and body["n_columns"] == 19
    assert body["n_drifted"] == sum(c["drifted"] for c in body["columns"])
    html = client.get("/monitoring/drift/report")
    assert html.status_code == 200 and "text/html" in html.headers["content-type"]
