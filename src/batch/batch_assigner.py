"""Background batch assigner that routes unassigned Open tickets to working team specialists."""

import json
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable

from src.config.config import settings
from src.config.jira_client import (
    assign_jira_issue,
    find_jira_user_account_id,
    is_jira_configured,
    transition_jira_issue,
)
from src.database.db import (
    assign_ticket_to_employee,
    get_support_agents_with_workload,
    lookup_tickets,
)
from src.logging.logger import get_logger

logger = get_logger("it_ops.batch_assigner", settings.log_dir, settings.log_level)

_SCHEDULER_LOCK = threading.Lock()
_SCHEDULER_STARTED = False
_LAST_BATCH_REPORT: dict[str, Any] = {
    "status": "initialized",
    "last_run_utc": None,
    "next_interval_seconds": settings.batch_interval_seconds,
    "processed_count": 0,
    "assigned": [],
    "skipped": [],
    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
}


def get_last_batch_report() -> dict[str, Any]:
    """Returns a copy of the most recent batch assignment summary."""
    return dict(_LAST_BATCH_REPORT)


def _deterministic_best_agent(eligible_agents: list[dict[str, Any]]) -> dict[str, Any]:
    """Selects the agent with fewest active tickets (tie-broken by employee_id)."""
    return sorted(eligible_agents, key=lambda a: (a["active_ticket_count"], a["employee_id"]))[0]


@traceable(name="scheduled_batch_ticket_assignment", run_type="chain")
def run_batch_ticket_assignment(
    db_path: Path = settings.db_path,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Assigns unassigned Open tickets to working specialists in IT or HR and sets status In Progress.

    Synchronizes JIRA Cloud assignment + transition BEFORE committing `In Progress` in SQLite so
    local database status never advances if JIRA fails to transition the issue.
    """
    batch_run_id = f"batch-{uuid.uuid4().hex[:8]}"
    start_ts = time.perf_counter()
    settings.configure_langsmith()

    logger.info(
        "Batch ticket assignment sweep started",
        extra={"node": "batch_assigner", "batch_run_id": batch_run_id},
    )

    unassigned = lookup_tickets(unassigned_only=True, db_path=db_path)

    summary: dict[str, Any] = {
        "batch_run_id": batch_run_id,
        "status": "completed",
        "last_run_utc": datetime.now(timezone.utc).isoformat(),
        "next_interval_seconds": settings.batch_interval_seconds,
        "processed_count": len(unassigned),
        "assigned": [],
        "skipped": [],
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }

    if not unassigned:
        summary["latency_ms"] = round((time.perf_counter() - start_ts) * 1000, 2)
        _LAST_BATCH_REPORT.update(summary)
        return summary

    llm_available = (
        use_llm
        and bool(settings.openai_api_key)
        and settings.openai_api_key != "your_openai_api_key_here"
    )
    llm = (
        ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.0,
            model_kwargs={"response_format": {"type": "json_object"}},
        )
        if llm_available
        else None
    )

    for ticket in unassigned:
        team = ticket["support_team"]
        requester_emp_id = ticket.get("employee_id")
        agents = get_support_agents_with_workload(support_team=team, db_path=db_path)
        working_agents = [a for a in agents if int(a.get("is_working_today", 0)) == 1]

        if not working_agents:
            reason = f"No {team} support agents are marked working today."
            logger.warning(
                reason,
                extra={
                    "employee_id": requester_emp_id,
                    "node": "batch_assigner",
                    "batch_run_id": batch_run_id,
                    "ticket_id": ticket["ticket_id"],
                    "support_team": team,
                },
            )
            summary["skipped"].append({"ticket_id": ticket["ticket_id"], "reason": reason})
            continue

        best_candidate = _deterministic_best_agent(working_agents)
        chosen_id = best_candidate["employee_id"]
        rationale = (
            f"Assigned to {best_candidate['full_name']} ({chosen_id}) — working today with "
            f"lowest {team} active workload ({best_candidate['active_ticket_count']} active tickets)."
        )

        if llm is not None:
            try:
                sys_msg = SystemMessage(
                    content=(
                        "You are an IT & HR Operations Dispatch AI. Select the best support agent for the OPEN ticket. "
                        "STRICT RULES: You MUST ONLY select an agent where `is_working_today == 1`, and you MUST "
                        "prioritize the agent with the minimum `active_ticket_count`. Return strictly valid JSON with keys "
                        "`selected_employee_id` and `rationale`."
                    )
                )
                usr_msg = HumanMessage(
                    content=json.dumps({"ticket": ticket, "working_team_agents": working_agents})
                )
                raw_ai = llm.invoke([sys_msg, usr_msg])
                usage = getattr(raw_ai, "usage_metadata", None) or {}
                p_tok = int(usage.get("input_tokens", 0))
                c_tok = int(usage.get("output_tokens", 0))
                t_tok = int(usage.get("total_tokens", p_tok + c_tok))
                summary["token_usage"]["prompt_tokens"] += p_tok
                summary["token_usage"]["completion_tokens"] += c_tok
                summary["token_usage"]["total_tokens"] += t_tok

                cleaned_content = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    str(raw_ai.content or "").strip(),
                    flags=re.IGNORECASE,
                )
                parsed = json.loads(cleaned_content)
                candidate_id = str(parsed.get("selected_employee_id", "")).strip().upper()
                valid_ids = {a["employee_id"] for a in working_agents}
                min_load = min(a["active_ticket_count"] for a in working_agents)
                min_load_ids = {a["employee_id"] for a in working_agents if a["active_ticket_count"] == min_load}
                if candidate_id in valid_ids and candidate_id in min_load_ids:
                    chosen_id = candidate_id
                    rationale = str(parsed.get("rationale") or rationale)
            except Exception as exc:
                logger.error(
                    "Batch assigner LLM fallback triggered",
                    extra={
                        "employee_id": requester_emp_id,
                        "node": "batch_assigner",
                        "batch_run_id": batch_run_id,
                        "ticket_id": ticket["ticket_id"],
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    },
                )

        chosen_agent = next((a for a in working_agents if a["employee_id"] == chosen_id), best_candidate)
        jira_key = (ticket.get("jira_issue_key") or "").strip().upper()

        if is_jira_configured() and jira_key:
            account_id = (chosen_agent.get("jira_account_id") or "").strip()
            if not account_id:
                account_id = (
                    find_jira_user_account_id(chosen_agent.get("email", ""))
                    or find_jira_user_account_id(chosen_agent.get("full_name", ""))
                    or ""
                )
            assign_res = assign_jira_issue(jira_key, account_id or None)
            if assign_res.get("error"):
                err_reason = f"JIRA assignee update failed for {jira_key}: {assign_res['error']}"
                logger.error(
                    err_reason,
                    extra={
                        "employee_id": requester_emp_id,
                        "node": "batch_assigner",
                        "batch_run_id": batch_run_id,
                        "ticket_id": ticket["ticket_id"],
                        "jira_issue_key": jira_key,
                        "assignee_id": chosen_id,
                    },
                )
                summary["skipped"].append({"ticket_id": ticket["ticket_id"], "reason": err_reason})
                continue

            transition_res = transition_jira_issue(jira_key, "In Progress")
            if not transition_res.get("updated"):
                err_reason = (
                    f"JIRA transition to 'In Progress' failed for {jira_key}: "
                    f"{transition_res.get('error') or transition_res.get('reason') or 'unknown error'}"
                )
                logger.error(
                    err_reason,
                    extra={
                        "employee_id": requester_emp_id,
                        "node": "batch_assigner",
                        "batch_run_id": batch_run_id,
                        "ticket_id": ticket["ticket_id"],
                        "jira_issue_key": jira_key,
                        "assignee_id": chosen_id,
                    },
                )
                summary["skipped"].append({"ticket_id": ticket["ticket_id"], "reason": err_reason})
                continue

        updated_ticket = assign_ticket_to_employee(
            ticket_id=ticket["ticket_id"],
            assignee_id=chosen_id,
            reason=rationale,
            db_path=db_path,
        )

        logger.info(
            "Ticket assigned and moved to In Progress",
            extra={
                "employee_id": requester_emp_id,
                "node": "batch_assigner",
                "batch_run_id": batch_run_id,
                "ticket_id": ticket["ticket_id"],
                "jira_issue_key": jira_key or None,
                "support_team": team,
                "assignee_id": chosen_id,
            },
        )
        summary["assigned"].append(updated_ticket)

    summary["latency_ms"] = round((time.perf_counter() - start_ts) * 1000, 2)
    _LAST_BATCH_REPORT.update(summary)
    return summary


def start_background_batch_scheduler(interval_seconds: int = settings.batch_interval_seconds) -> bool:
    """Starts a singleton daemon thread running run_batch_ticket_assignment periodically."""
    global _SCHEDULER_STARTED
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return False

        def _worker() -> None:
            logger.info(
                f"Background batch assignment scheduler started (interval={interval_seconds}s)",
                extra={"node": "batch_scheduler", "interval_seconds": interval_seconds},
            )
            while True:
                try:
                    run_batch_ticket_assignment()
                except Exception as exc:
                    logger.error(
                        "Background batch scheduler iteration failed",
                        extra={"node": "batch_scheduler", "error": str(exc), "error_type": type(exc).__name__},
                        exc_info=True,
                    )
                time.sleep(interval_seconds)

        thread = threading.Thread(target=_worker, name="it-hr-batch-assigner", daemon=True)
        thread.start()
        _SCHEDULER_STARTED = True
        return True
