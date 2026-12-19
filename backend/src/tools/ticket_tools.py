"""LangChain tools for ticket lookup, creation, and completion with optional Jira Cloud sync."""

import json
import re
import time
from typing import Any, Literal
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config.config import settings
from src.config.jira_client import (
    create_jira_issue,
    get_jira_issue,
    is_jira_configured,
    transition_jira_issue,
)
from src.database.db import (
    create_ticket_record,
    find_duplicate_ticket,
    get_employee,
    get_jira_ticket_url,
    lookup_tickets,
    mark_ticket_done,
    sync_ticket_with_jira_key,
)
from src.logging.logger import get_logger
from src.tools.triage_helpers import (
    build_agentic_description,
    infer_priority_from_keywords,
    infer_support_team,
    polish_issue_summary,
)

logger = get_logger("it_ops.tools.ticket", settings.log_dir, settings.log_level)


class TicketLookupInput(BaseModel):
    employee_id: str | None = Field(default=None, description="Requester/owner Employee ID such as EMP0001")
    assigned_to: str | None = Field(default=None, description="Assignee Employee ID such as EMP0002 to fetch tickets assigned to that employee")
    ticket_id: str | None = Field(default=None, description="Ticket ID such as CORPIT-1001 or CORPHR-1001")


class TicketCreateInput(BaseModel):
    employee_id: str = Field(..., description="Verified employee ID (e.g., EMP0001)")
    support_team: Literal["IT", "HR"] = Field(..., description="Target department: 'IT' (CORPIT-*) or 'HR' (CORPHR-*)")
    category: str = Field(default="General Support", min_length=2, max_length=60, description="Issue category")
    priority: Literal["Low", "Medium", "High"] = Field(default="Medium", description="Ticket priority")
    subject: str = Field(..., min_length=4, max_length=140, description="Short issue summary")
    description: str = Field(..., min_length=4, max_length=1500, description="Detailed issue description")


class TicketCompleteInput(BaseModel):
    ticket_id: str = Field(..., description="Ticket ID to mark as Done")
    employee_id: str = Field(..., description="Confirmed employee ID to verify against the ticket")


def _enrich_tickets_with_jira(tickets: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not tickets:
        return None
    for t in tickets:
        t["jira_url"] = get_jira_ticket_url(t["ticket_id"], t.get("jira_issue_key"))

    if not is_jira_configured():
        return None

    target_key = (tickets[0].get("jira_issue_key") or tickets[0].get("ticket_id") or "").strip().upper()
    if not target_key:
        return None

    jira_info = get_jira_issue(issue_key=target_key)
    if jira_info.get("found"):
        if jira_info.get("browse_url"):
            tickets[0]["jira_url"] = jira_info["browse_url"]
        tickets[0]["jira_status"] = jira_info.get("status")
        tickets[0]["jira_assignee"] = jira_info.get("assignee")
    return jira_info


@tool("ticket_lookup", args_schema=TicketLookupInput)
def ticket_lookup_tool(
    employee_id: str | None = None,
    assigned_to: str | None = None,
    ticket_id: str | None = None,
) -> str:
    """Queries existing CORPIT-* or CORPHR-* tickets from SQLite by ticket ID, assignee, or requester."""
    t0 = time.perf_counter()
    clean_emp = employee_id.strip().upper() if employee_id else None
    clean_assignee = assigned_to.strip().upper() if assigned_to else None
    clean_tid = ticket_id.strip().upper() if ticket_id else None

    logger.info(
        "Tool call started: ticket_lookup",
        extra={
            "employee_id": clean_emp or clean_assignee,
            "ticket_id": clean_tid,
            "tool": "ticket_lookup",
            "tool_args": {"employee_id": clean_emp, "assigned_to": clean_assignee, "ticket_id": clean_tid},
        },
    )
    try:
        if not clean_emp and not clean_assignee and not clean_tid:
            return json.dumps({
                "found": False,
                "needs_employee_id": True,
                "message": "Please provide your Employee ID (e.g., EMP0001) so I can look up your tickets.",
            })

        if clean_tid:
            tickets = lookup_tickets(ticket_id=clean_tid)
            jira_info = _enrich_tickets_with_jira(tickets)
            owner_emp = get_employee(tickets[0]["employee_id"]) if tickets else None
            return json.dumps({
                "found": len(tickets) > 0,
                "employee": owner_emp,
                "tickets": tickets,
                "jira_issue": jira_info,
                "message": None if tickets else f"No ticket found with ID '{clean_tid}'.",
            })

        target_emp = clean_assignee or clean_emp
        emp_record = get_employee(target_emp) if target_emp else None
        if target_emp and not emp_record:
            return json.dumps({
                "found": False,
                "invalid_employee_id": True,
                "message": f"Employee ID '{target_emp}' was not found in the directory.",
            })

        if clean_assignee:
            tickets = lookup_tickets(assigned_to=clean_assignee)
            lookup_mode = "assigned_to"
        else:
            tickets = lookup_tickets(employee_id=clean_emp)
            lookup_mode = "employee_id"

        jira_info = _enrich_tickets_with_jira(tickets)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Tool call completed: ticket_lookup",
            extra={"employee_id": target_emp, "tool": "ticket_lookup", "tool_status": "success", "latency_ms": latency_ms},
        )
        return json.dumps({
            "found": len(tickets) > 0,
            "lookup_mode": lookup_mode,
            "employee": emp_record,
            "tickets": tickets,
            "jira_issue": jira_info,
            "message": None if tickets else f"No tickets found matching '{target_emp}'.",
        })
    except Exception as exc:
        logger.error(
            "Tool call failed: ticket_lookup",
            extra={"employee_id": employee_id, "ticket_id": ticket_id, "tool": "ticket_lookup", "error": str(exc)},
            exc_info=True,
        )
        return json.dumps({"found": False, "error": f"Ticket lookup failed: {exc}"})


@tool("create_ticket", args_schema=TicketCreateInput)
def create_ticket_tool(
    employee_id: str,
    support_team: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
) -> str:
    """Creates a support ticket in SQLite and optionally syncs it to JIRA Cloud when JIRA is enabled."""
    t0 = time.perf_counter()
    logger.info(
        "Tool call started: create_ticket",
        extra={
            "employee_id": employee_id,
            "support_team": support_team,
            "tool": "create_ticket",
            "tool_args": {"employee_id": employee_id, "support_team": support_team, "priority": priority, "subject": subject},
        },
    )
    try:
        emp_record = get_employee(employee_id)
        if not emp_record:
            return json.dumps({
                "created": False,
                "reason": "invalid_employee_id",
                "message": f"Cannot create ticket: Employee ID '{employee_id}' was not found.",
            })

        polished_subject = polish_issue_summary(subject)
        raw_issue_details = re.sub(
            r"^\[Agentic Triage Summary\].*?Issue Details:\s*",
            "",
            (description or "").strip(),
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()
        polished_desc_input = polish_issue_summary(raw_issue_details) or raw_issue_details
        combined_signal = f"{polished_subject} {polished_desc_input}"
        resolved_team = support_team.strip().upper() if support_team else infer_support_team(combined_signal)
        resolved_priority = (
            "High"
            if infer_priority_from_keywords(combined_signal) == "High"
            else (priority.strip().title() if priority else "Medium")
        )
        structured_desc = build_agentic_description(
            emp_record["employee_id"],
            resolved_team,
            resolved_priority,
            polished_desc_input,
        )

        duplicate = find_duplicate_ticket(
            employee_id=emp_record["employee_id"],
            support_team=resolved_team,
            category=category,
            subject=polished_subject,
        )
        if duplicate:
            return json.dumps({
                "created": False,
                "reason": "duplicate_ticket",
                "existing_ticket": duplicate,
                "message": f"An active ticket ({duplicate['ticket_id']}) already exists for this issue.",
            })

        ticket = create_ticket_record(
            employee_id=emp_record["employee_id"],
            support_team=resolved_team,
            category=category,
            priority=resolved_priority,
            subject=polished_subject,
            description=structured_desc,
        )

        jira_sync = create_jira_issue(
            summary=polished_subject,
            description=structured_desc,
            support_team=resolved_team,
            category=category,
            priority=resolved_priority,
            employee_id=emp_record["employee_id"],
            ticket_id=ticket["ticket_id"],
        )
        if jira_sync.get("created") and jira_sync.get("key"):
            synced = sync_ticket_with_jira_key(ticket["ticket_id"], jira_sync["key"])
            if synced:
                ticket = synced
        final_key = (ticket.get("jira_issue_key") or ticket.get("ticket_id") or "").strip().upper()
        if final_key and not str(ticket.get("description") or "").startswith(f"[{final_key}]"):
            prefixed_local_desc = f"[{final_key}] {structured_desc}"
            try:
                from src.database.db import get_connection
                with get_connection() as conn:
                    conn.execute(
                        "UPDATE tickets SET description = ? WHERE ticket_id = ?",
                        (prefixed_local_desc, ticket["ticket_id"]),
                    )
                ticket["description"] = prefixed_local_desc
            except Exception:
                pass
        ticket["jira_url"] = get_jira_ticket_url(
            ticket.get("jira_issue_key") or ticket["ticket_id"],
            ticket.get("jira_issue_key"),
        )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Tool call completed: create_ticket",
            extra={
                "employee_id": emp_record["employee_id"],
                "support_team": resolved_team,
                "ticket_id": ticket["ticket_id"],
                "jira_issue_key": ticket.get("jira_issue_key"),
                "tool": "create_ticket",
                "tool_status": "success",
                "latency_ms": latency_ms,
            },
        )
        return json.dumps({
            "created": True,
            "storage_mode": "db_and_jira" if jira_sync.get("created") else "db_only",
            "ticket": ticket,
            "employee": emp_record,
            "jira_sync": jira_sync,
        })
    except Exception as exc:
        logger.error(
            "Tool call failed: create_ticket",
            extra={"employee_id": employee_id, "tool": "create_ticket", "error": str(exc)},
            exc_info=True,
        )
        return json.dumps({"created": False, "error": f"Ticket creation failed: {exc}"})


@tool("complete_ticket", args_schema=TicketCompleteInput)
def complete_ticket_tool(ticket_id: str, employee_id: str) -> str:
    """Transitions an In Progress ticket to Done in JIRA (if enabled) and SQLite after verifying ownership."""
    clean_tid = (ticket_id or "").strip().upper()
    clean_emp = (employee_id or "").strip().upper()
    logger.info(
        "Tool call started: complete_ticket",
        extra={"employee_id": clean_emp, "ticket_id": clean_tid, "tool": "complete_ticket"},
    )
    matches = lookup_tickets(ticket_id=clean_tid)
    if not matches:
        return json.dumps({
            "completed": False,
            "reason": "not_found",
            "message": f"I couldn't find ticket `{clean_tid}`. Please double-check the Ticket ID and try again.",
        })

    tk = matches[0]
    associated_ids = {
        str(tk.get("employee_id") or "").strip().upper(),
        str(tk.get("assigned_to") or "").strip().upper(),
    } - {""}

    if clean_emp not in associated_ids:
        logger.warning(
            "Employee ID mismatch during ticket completion",
            extra={"employee_id": clean_emp, "ticket_id": clean_tid, "tool": "complete_ticket"},
        )
        return json.dumps({
            "completed": False,
            "reason": "employee_mismatch",
            "message": (
                f"Employee ID `{clean_emp}` does not match ticket `{clean_tid}`. "
                "Verification failed, so no changes were made to the ticket status. "
                "Please verify your Employee ID and Ticket ID independently."
            ),
        })

    current_status = str(tk.get("status") or "").strip()
    if current_status.lower() != "in progress":
        logger.warning(
            "Blocked premature ticket completion; ticket is not In Progress",
            extra={
                "employee_id": clean_emp,
                "ticket_id": clean_tid,
                "tool": "complete_ticket",
                "current_status": current_status,
            },
        )
        return json.dumps({
            "completed": False,
            "reason": "invalid_status_transition",
            "current_status": current_status,
            "message": (
                f"Ticket `{tk['ticket_id']}` is currently **`{current_status}`** and cannot be moved to **Done** yet. "
                "A ticket must first be assigned and moved to **`In Progress`** before it can be marked **Done**."
            ),
        })

    jira_key = (tk.get("jira_issue_key") or clean_tid).strip().upper()
    jira_transition: dict[str, Any] = {"skipped": True}
    if is_jira_configured() and jira_key:
        jira_transition = transition_jira_issue(jira_key, "Done")
        if not jira_transition.get("updated"):
            err_detail = jira_transition.get("error") or jira_transition.get("reason") or "JIRA workflow transition rejected."
            logger.error(
                "JIRA transition to Done failed; SQLite status left unchanged",
                extra={
                    "employee_id": clean_emp,
                    "ticket_id": tk["ticket_id"],
                    "jira_issue_key": jira_key,
                    "tool": "complete_ticket",
                    "error": err_detail,
                },
            )
            return json.dumps({
                "completed": False,
                "reason": "jira_transition_failed",
                "jira_transition": jira_transition,
                "message": (
                    f"Could not move `{tk['ticket_id']}` to **Done** because JIRA failed to transition the issue: "
                    f"`{err_detail}`. Local database status remains **`{current_status}`**."
                ),
            })

    try:
        updated = mark_ticket_done(
            ticket_id=clean_tid,
            reason=f"Completed and confirmed by employee {clean_emp}",
        )
    except ValueError as exc:
        return json.dumps({
            "completed": False,
            "reason": "invalid_status_transition",
            "message": str(exc),
        })

    updated["jira_url"] = get_jira_ticket_url(updated["ticket_id"], updated.get("jira_issue_key"))

    logger.info(
        "Ticket marked Done",
        extra={"employee_id": clean_emp, "ticket_id": updated["ticket_id"], "tool": "complete_ticket"},
    )
    return json.dumps({
        "completed": True,
        "ticket": updated,
        "jira_transition": jira_transition,
        "message": f"Ticket `{updated['ticket_id']}` has been moved to **Done**.",
    })