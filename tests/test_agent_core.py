"""Agent loop logic without a database or network."""

from __future__ import annotations

import json
from typing import Any

from retainiq.agent.core import Tool, answer, call_tool


def _tools() -> list[Tool]:
    def add(a: int, b: int) -> dict[str, int]:
        return {"sum": a + b}

    schema = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}
    return [Tool("add", "add two numbers", schema, add)]


class Loop:
    """Calls a tool forever, to test the step limit."""

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return {"content": None, "tool_calls": [{"id": "x", "name": "add", "arguments": "{}"}]}


def test_call_tool_errors_are_reported_not_raised() -> None:
    tools = {t.name: t for t in _tools()}
    assert call_tool(tools, "add", json.dumps({"a": 1, "b": 2}))[1] == {"sum": 3}
    assert "invalid arguments" in call_tool(tools, "add", "{not json")[1]["error"]
    assert "invalid arguments" in call_tool(tools, "add", "[1, 2]")[1]["error"]
    assert "bad arguments" in call_tool(tools, "add", json.dumps({"a": 1}))[1]["error"]
    assert "unknown tool" in call_tool(tools, "sub", "{}")[1]["error"]


def test_step_limit_stops_runaway_loops() -> None:
    out = answer(Loop(), _tools(), "go")
    assert "could not finish" in out["answer"]
    assert len(out["trace"]) == 6 and all("error" in t["result"] for t in out["trace"])


def test_env_file_loader(tmp_path: Any, monkeypatch: Any) -> None:
    from app.settings import load_env_file

    env = tmp_path / ".env"
    env.write_text('# comment\nexport A_KEY="abc"\nB_KEY=1=2\nPRESET=new\n', encoding="utf-8")
    monkeypatch.delenv("A_KEY", raising=False)
    monkeypatch.delenv("B_KEY", raising=False)
    monkeypatch.setenv("PRESET", "old")
    load_env_file(env)
    import os

    assert os.environ["A_KEY"] == "abc" and os.environ["B_KEY"] == "1=2"
    assert os.environ["PRESET"] == "old"  # existing values are not overridden


def test_grounding_flags_invented_numbers() -> None:
    from retainiq.agent.grounding import ungrounded_numbers

    trace = [{"tool": "t", "result": {"risk": 0.9461, "saved": 3281.1601, "rate": 0.35, "n": 709}}]
    ok = "709 customers; risk 0.946; saves 3,281.16 (about 3,281); 35% acceptance; top 5."
    assert ungrounded_numbers(ok, "", trace) == []
    assert ungrounded_numbers("Customer 1400-MMYXY saves 1,250.00", "", trace) == ["1250.00"]
    assert ungrounded_numbers("budget 500 leaves 2,781.16", "budget of 500?", trace) == ["2781.16"]
    # non-breaking hyphens in IDs and spaces as thousands separators
    assert ungrounded_numbers("Customer 1400‑MMYXY saves 3 281.16", "", trace) == []
    assert ungrounded_numbers("saves 3 281.16 of 12 000", "", trace) == ["12000"]
