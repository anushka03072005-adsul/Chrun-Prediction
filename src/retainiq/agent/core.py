"""Tool-calling retention analyst agent (LLM-agnostic loop + a Groq client).

The loop sends the conversation and tool schemas to a chat model, executes the tool calls it
asks for, feeds results back, and stops when the model answers. Every step is yielded as an
event so callers can stream it, and the full trace is returned with the answer.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

SYSTEM_PROMPT = """You are RetainIQ, a retention analyst assistant for a telecom company.

You answer questions about customers' churn risk, their expected value, what retention offer to
make, and how to spend a campaign budget, using ONLY the tools provided.

Rules:
1. Every number in your answer (risks, probabilities, money, counts, percentages) must come
   from a tool result in this conversation. Never estimate, invent or recall numbers.
2. If the tools cannot answer the question, say so plainly and say what you can answer instead.
3. Call a tool whenever the question needs data; do not ask the user for data a tool can fetch.
4. Money is in the dataset's currency units: write amounts as "currency units", never with a
   currency symbol such as $ or ₹. Campaign results are model-based expectations that
   depend on the acceptance-rate and cost assumptions returned by the tools; mention this when
   you report campaign numbers.
5. Churn risk is a calibrated probability; customers at or above the decision threshold are
   "at risk". Recommendations are associations learned from data, not guaranteed effects.
6. Retention offers may ONLY come from recommend_actions (one customer) or plan_campaign
   (a budget). Never describe, name or price an offer that a tool did not return. If a question
   asks both why a customer may churn and what to offer, call explain_customer AND
   recommend_actions.
7. Be concise: lead with the answer, then the key supporting numbers.
"""

MAX_STEPS = 6


@dataclass
class Tool:
    """A tool the model can call: JSON-schema parameters and a Python implementation."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        """OpenAI-compatible tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ChatClient(Protocol):
    """Minimal chat-completions interface (one assistant message per call)."""

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Return the assistant message: ``{"content": str|None, "tool_calls": [...]}``."""
        ...


class GroqClient:
    """Groq chat completions (OpenAI-compatible endpoint) over ``httpx``."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self, api_key: str, model: str, temperature: float = 0.0, timeout: float = 60.0
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._http = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """One chat completion; retries briefly on rate limits and server errors."""
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        for attempt in range(4):
            r = self._http.post(self.URL, json=body)
            if r.status_code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(float(r.headers.get("retry-after", 2 ** (attempt + 1))))
                continue
            r.raise_for_status()
            break
        msg: dict[str, Any] = r.json()["choices"][0]["message"]
        return {
            "content": msg.get("content"),
            "tool_calls": [
                {
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"].get("arguments") or "{}",
                }
                for tc in msg.get("tool_calls") or []
            ],
        }


def call_tool(tools: dict[str, Tool], name: str, raw_args: str) -> tuple[dict[str, Any], Any]:
    """Run one tool call; errors become a result the model can read (never raised)."""
    try:
        args = json.loads(raw_args) if raw_args else {}
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        return {}, {"error": f"invalid arguments: {exc}"}
    tool = tools.get(name)
    if tool is None:
        return args, {"error": f"unknown tool {name!r}; available: {sorted(tools)}"}
    try:
        return args, tool.fn(**args)
    except TypeError as exc:
        return args, {"error": f"bad arguments for {name}: {exc}"}
    except LookupError as exc:
        return args, {"error": str(exc)}
    except Exception as exc:  # report, do not crash the conversation
        return args, {"error": f"{type(exc).__name__}: {exc}"}


def run_agent(
    client: ChatClient,
    tools: list[Tool],
    question: str,
    history: list[dict[str, str]] | None = None,
    max_steps: int = MAX_STEPS,
) -> Iterator[dict[str, Any]]:
    """Yield events: ``tool_call``, ``tool_result``, then ``answer`` (with the full ``trace``)."""
    registry = {t.name: t for t in tools}
    schemas = [t.schema() for t in tools]
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [m for m in history or [] if m.get("role") in ("user", "assistant")]
    messages.append({"role": "user", "content": question})
    trace: list[dict[str, Any]] = []
    for _ in range(max_steps):
        reply = client.complete(messages, schemas)
        calls = reply.get("tool_calls") or []
        if not calls:
            yield {"type": "answer", "content": reply.get("content") or "", "trace": trace}
            return
        messages.append(
            {
                "role": "assistant",
                "content": reply.get("content"),
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for c in calls
                ],
            }
        )
        for c in calls:
            yield {"type": "tool_call", "name": c["name"], "arguments": c["arguments"]}
            args, result = call_tool(registry, c["name"], c["arguments"])
            trace.append({"tool": c["name"], "arguments": args, "result": result})
            yield {"type": "tool_result", "name": c["name"], "result": result}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": json.dumps(result, default=str),
                }
            )
    yield {
        "type": "answer",
        "content": "I could not finish within the allowed number of tool calls. "
        "Please ask a narrower question.",
        "trace": trace,
    }


def answer(
    client: ChatClient,
    tools: list[Tool],
    question: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run the agent to completion: ``{"answer": str, "trace": [...]}``."""
    final: dict[str, Any] = {}
    for event in run_agent(client, tools, question, history):
        if event["type"] == "answer":
            final = event
    return {"answer": final.get("content", ""), "trace": final.get("trace", [])}
