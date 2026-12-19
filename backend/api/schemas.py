"""Pydantic request and response schemas for the IT & HR Operations Assistant REST API."""

from typing import Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Payload for sending a user message to a LangGraph conversation thread."""

    thread_id: str = Field(..., min_length=1, description="Conversation thread identifier")
    message: str = Field(..., min_length=1, description="User natural-language prompt")
    employee_id: str | None = Field(default=None, description="Optional known employee ID context")


class TokenSummary(BaseModel):
    """Aggregated token consumption for a single chat turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    """Structured response returned after executing one LangGraph turn."""

    thread_id: str
    reply: str
    employee_id: str | None = None
    last_intent: str | None = None
    last_created_ticket: dict[str, Any] | None = None
    tools_used: list[str] = Field(default_factory=list)
    token_usage: TokenSummary
    token_info: TokenSummary
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    new_tool_events: list[dict[str, Any]] = Field(default_factory=list)
    flow_steps: list[dict[str, Any]] = Field(default_factory=list)


class SessionStateResponse(BaseModel):
    """Hydrated conversation state snapshot for a given thread_id."""

    thread_id: str
    chat_history: list[dict[str, Any]] = Field(default_factory=list)
    last_tool_events: list[dict[str, Any]] = Field(default_factory=list)
    token_usage_log: list[dict[str, Any]] = Field(default_factory=list)
    flow_steps: list[dict[str, Any]] = Field(default_factory=list)
    last_created_ticket: dict[str, Any] | None = None
    known_employee_id: str = "EMP0001"


class AssignTicketRequest(BaseModel):
    """Payload for manually assigning a ticket to an IT or HR specialist."""

    assignee_id: str = Field(..., min_length=1, description="Target specialist Employee ID (e.g., EMP0002)")
    reason: str | None = Field(default=None, description="Optional assignment audit note")


class HealthResponse(BaseModel):
    """Service health and integration status payload."""

    status: str
    jira_configured: bool
    jira_enabled: bool
    embedded_batch_worker: bool