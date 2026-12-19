"""Backward-compatible re-export; implementation lives in src.agents."""
from src.agents.helpers import (
    KEEP_RECENT_MESSAGES,
    SUMMARIZE_THRESHOLD,
    _build_jira_description,
    _extract_employee_id,
    _extract_ticket_id,
    _is_assigned_tickets_request,
    _is_completion_request,
    _is_employee_details_request,
    _is_informational_query,
    _is_pure_policy_query,
    _is_unresolved_issue_query,
    _parse_yes_no,
)
from src.agents.main_graph import build_assistant_graph, create_sqlite_checkpointer
from src.agents.prompts import SUMMARY_SYSTEM_PROMPT, SYSTEM_PROMPT
from src.config.config import settings

__all__ = [
    "build_assistant_graph",
    "create_sqlite_checkpointer",
    "SYSTEM_PROMPT",
    "SUMMARY_SYSTEM_PROMPT",
    "SUMMARIZE_THRESHOLD",
    "KEEP_RECENT_MESSAGES",
    "settings",
]