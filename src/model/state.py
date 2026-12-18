"""State schema definitions for the LangGraph IT & HR Operations Assistant."""

from typing import Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AssistantState(TypedDict):
    """Shared state persisted across LangGraph nodes and SQLite checkpoints.

    Attributes:
        messages: Conversation message history merged via ``add_messages``.
        conversation_summary: Rolling summary of older messages when history exceeds threshold.
        summarized_message_count: Number of earlier messages already folded into summary.
        employee_id: Active or verified employee identifier (e.g., ``EMP0001``).
        employee_profile: Employee directory metadata dictionary for the active employee.
        last_intent: Most recent routing/decision intent recorded by the agent node.
        pending_escalation: State dict tracking guided troubleshooting -> ticket creation flow.
        pending_completion: State dict tracking ticket completion (`Done`) double-confirmation flow.
        last_created_ticket: Metadata dictionary for the most recently created ticket.
        flow_steps: Ordered list of completed flow step records for UI inspection.
        tool_events: History of tool invocations and outputs in the current session.
        token_usage_log: Token telemetry entries across LLM steps.
        error_message: Last user-facing or operational error message, if any.
    """

    messages: Annotated[list[Any], add_messages]
    conversation_summary: str | None
    summarized_message_count: int
    employee_id: str | None
    employee_profile: dict[str, Any] | None
    last_intent: str | None
    pending_escalation: dict[str, Any] | None
    pending_completion: dict[str, Any] | None
    pending_assigned_lookup: dict[str, Any] | None
    last_created_ticket: dict[str, Any] | None
    flow_steps: list[dict[str, Any]]
    tool_events: list[dict[str, Any]]
    token_usage_log: list[dict[str, Any]]
    error_message: str | None
    _latest_human_text: str | None
