"""Phase 6 agent: read-only database access, tools on real data, SSE loop with a fake LLM."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from tests.api.conftest import seed

pytestmark = pytest.mark.api


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO campaigns (budget, policy, filters, n_selected, spent, expected_saved, "
        "selected, model_version, created_at) VALUES (1, 'x', '{}', 0, 0, 0, '[]', 'v', now())",
        "UPDATE scores SET risk = 0",
        "DELETE FROM customers",
        "DROP TABLE recommendations",
    ],
)
def test_agent_cannot_write(
    clean_db: str, service: Any, raw_csv: pd.DataFrame, statement: str
) -> None:
    from app.agent_tools import readonly_sessions

    seed(clean_db, service, raw_csv, 5)
    with (
        readonly_sessions(clean_db)() as s,
        pytest.raises(DBAPIError, match="read-only transaction"),
    ):
        s.execute(text(statement))
        s.commit()
    with create_engine(clean_db).connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM customers")).scalar() == 5
        assert conn.execute(text("SELECT count(*) FROM campaigns")).scalar() == 0
        assert (conn.execute(text("SELECT min(risk) FROM scores")).scalar() or 0) > 0


def test_tools_on_seeded_data(clean_db: str, service: Any, raw_csv: pd.DataFrame) -> None:
    from app.agent_tools import build_tools, readonly_sessions

    from retainiq.agent.core import call_tool

    ids = seed(clean_db, service, raw_csv, 80)
    tools = {t.name: t for t in build_tools(readonly_sessions(clean_db), service)}
    assert set(tools) == {
        "query_customers",
        "explain_customer",
        "recommend_actions",
        "plan_campaign",
        "get_model_info",
    }
    q = tools["query_customers"].fn(at_risk=True, contract="Month-to-month", limit=5)
    assert (
        len(q["customers"]) <= 5 <= q["total_matching"]
        or len(q["customers"]) == q["total_matching"]
    )
    assert all(c["at_risk"] and c["contract"] == "Month-to-month" for c in q["customers"])
    var = [c["value_at_risk"] for c in q["customers"]]
    assert var == sorted(var, reverse=True)

    top = q["customers"][0]["customer_id"]
    ex = tools["explain_customer"].fn(customer_id=top)
    assert ex["churn_risk"] == q["customers"][0]["churn_risk"] and ex["top_drivers"]
    rec = tools["recommend_actions"].fn(customer_id=top)
    nets = [r["expected_net_value"] for r in rec["recommendations"]]
    assert nets == sorted(nets, reverse=True)

    camp = tools["plan_campaign"].fn(budget=120.0)
    assert camp["result"]["spent"] <= 120.0 + 1e-6 and len(camp["comparison"]) == 4
    with create_engine(clean_db).connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM campaigns")).scalar() == 0  # not saved

    info = tools["get_model_info"].fn()
    assert info["model_version"] == service.model_version

    _, missing = call_tool(tools, "explain_customer", json.dumps({"customer_id": "NOPE"}))
    assert "not found" in missing["error"]
    _, bad = call_tool(tools, "query_customers", json.dumps({"contract": "Weekly"}))
    assert "invalid filters" in bad["error"]
    _, unknown = call_tool(tools, "drop_tables", "{}")
    assert "unknown tool" in unknown["error"]
    assert ids


class FakeLLM:
    """Scripted model: asks for one tool call, then answers using its result."""

    def __init__(self) -> None:
        self.seen: list[list[dict[str, Any]]] = []

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.seen.append(messages)
        assert {t["function"]["name"] for t in tools} >= {"query_customers", "plan_campaign"}
        if messages[-1]["role"] == "user":
            return {
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "query_customers",
                        "arguments": json.dumps({"at_risk": True, "limit": 3}),
                    }
                ],
            }
        result = json.loads(messages[-1]["content"])
        return {"content": f"{result['total_matching']} customers are at risk.", "tool_calls": []}


def _events(raw: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in raw.splitlines()
        if line.startswith("data: ")
    ]


def test_agent_chat_streams_trace(clean_db: str, service: Any, raw_csv: pd.DataFrame) -> None:
    from app.main import create_app
    from app.settings import Settings
    from fastapi.testclient import TestClient

    seed(clean_db, service, raw_csv, 30)
    fake = FakeLLM()
    settings = Settings(clean_db, "redis://unused", 10, 5.0, False)
    with TestClient(create_app(settings, service=service, agent_client=fake)) as c:
        r = c.post("/agent/chat", json={"message": "How many customers are at risk?"})
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = _events(r.text)
        assert [e["type"] for e in events] == ["tool_call", "tool_result", "answer"]
        final = events[-1]
        total = final["trace"][0]["result"]["total_matching"]
        assert final["content"] == f"{total} customers are at risk."
        assert final["trace"][0]["tool"] == "query_customers"
        assert fake.seen[0][0]["role"] == "system" and "Every number" in fake.seen[0][0]["content"]

        assert c.post("/agent/chat", json={"message": ""}).status_code == 422


def test_agent_unconfigured(clean_db: str, service: Any) -> None:
    from app.main import create_app
    from app.settings import Settings
    from fastapi.testclient import TestClient

    settings = Settings(clean_db, "redis://unused", 10, 5.0, False, groq_api_key=None)
    with TestClient(create_app(settings, service=service)) as c:
        r = c.post("/agent/chat", json={"message": "hi"})
        assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]
