"""``POST /agent/chat``: the retention analyst agent, streamed as Server-Sent Events."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent_tools import build_tools, readonly_sessions
from app.deps import get_service
from retainiq.agent.core import ChatClient, GroqClient, run_agent
from retainiq.service import ScoringService

router = APIRouter(tags=["agent"])


class ChatMessage(BaseModel):
    """A previous turn of the conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    """``POST /agent/chat`` body."""

    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


def _client(request: Request) -> ChatClient:
    client: ChatClient | None = getattr(request.app.state, "agent_client", None)
    if client is not None:
        return client
    s = request.app.state.settings
    if not s.groq_api_key:
        raise HTTPException(503, "agent not configured: set GROQ_API_KEY")
    client = GroqClient(s.groq_api_key, s.groq_model)
    request.app.state.agent_client = client
    return client


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"


@router.post("/agent/chat", response_class=StreamingResponse)
def chat(
    body: ChatRequest,
    request: Request,
    service: Annotated[ScoringService, Depends(get_service)],
) -> StreamingResponse:
    """Stream ``tool_call`` / ``tool_result`` events, then ``answer`` with the full tool-call
    trace. Tools are read-only; every number in the answer should come from a tool result."""
    client = _client(request)
    tools = build_tools(readonly_sessions(request.app.state.settings.database_url), service)
    history = [m.model_dump() for m in body.history]

    def events() -> Iterator[str]:
        try:
            for event in run_agent(client, tools, body.message, history):
                yield _sse(event)
        except Exception as exc:  # LLM/API failure: report it on the stream
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )
