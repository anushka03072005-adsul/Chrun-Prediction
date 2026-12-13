"""Health, model info, single scoring and validation errors."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

pytestmark = pytest.mark.api

CUSTOMER: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 170.0,
}


def test_health_and_model_info(client: Any, service: Any) -> None:
    h = client.get("/health").json()
    assert h == {"status": "ok", "model_version": service.model_version, "database": True}
    info = client.get("/model/info").json()
    assert info["model_version"] == service.model_version
    assert info["risk_model"]["mlflow_run_id"] in service.model_version
    assert info["risk_model"]["threshold"] == pytest.approx(service.threshold)
    assert 0 < info["risk_model"]["test_metrics"]["pr_auc"] < 1
    assert info["business_assumptions"]["campaign_acceptance"]


def test_openapi_docs_render(client: Any) -> None:
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in [
        "/score",
        "/batch",
        "/customers",
        "/customers/{customer_id}",
        "/campaigns/plan",
        "/model/info",
        "/health",
    ]:
        assert p in paths


def test_score_one_customer(client: Any, service: Any) -> None:
    r = client.post(
        "/score", json={**CUSTOMER, "customer_id": "new-1"}, headers={"X-Request-ID": "req-123"}
    )
    assert r.status_code == 200, r.text
    assert r.headers["X-Request-ID"] == "req-123"
    body = r.json()
    direct = service.score(pd.DataFrame([CUSTOMER], index=["new-1"]))[0]
    assert body["risk"] == pytest.approx(direct.risk)
    assert body["at_risk"] == (direct.risk >= service.threshold)
    o = body["outlook"]
    assert 0 <= o["p_churn_3m"] <= o["p_churn_6m"] <= o["p_churn_12m"] <= 1
    assert o["clv"] == pytest.approx(direct.clv)
    assert 1 <= len(body["drivers"]) <= 5
    nets = [rec["expected_net_value"] for rec in body["recommendations"]]
    assert len(nets) <= 3 and nets == sorted(nets, reverse=True) and all(n > 0 for n in nets)
    assert [rec["rank"] for rec in body["recommendations"]] == list(range(1, len(nets) + 1))
    assert "X-Request-ID" in client.get("/health").headers  # generated when not supplied


@pytest.mark.parametrize(
    ("change", "field", "fragment"),
    [
        ({"tenure": -1}, "tenure", "greater than or equal to 0"),
        ({"Contract": "Weekly"}, "Contract", "Month-to-month"),
        ({"MonthlyCharges": "lots"}, "MonthlyCharges", "valid number"),
        ({"TechSupport": "No internet service"}, None, "InternetService"),
        ({"tenure": 0, "TotalCharges": 10.0}, None, "tenure 0"),
        ({"favourite_colour": "blue"}, "favourite_colour", "Extra inputs"),
    ],
)
def test_score_validation_errors(
    client: Any, change: dict[str, Any], field: str | None, fragment: str
) -> None:
    r = client.post("/score", json={**CUSTOMER, **change})
    assert r.status_code == 422
    body = r.json()
    assert body["request_id"] and body["request_id"] != "-"
    err = body["detail"][0]
    assert fragment in err["message"]
    if field is not None:
        assert err["field"] == field


def test_score_missing_field(client: Any) -> None:
    payload = {k: v for k, v in CUSTOMER.items() if k != "Contract"}
    err = client.post("/score", json=payload).json()["detail"][0]
    assert err == {"field": "Contract", "message": "Field required", "input": payload}
