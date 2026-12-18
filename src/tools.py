"""LangChain tools for hybrid KB search, employee lookup, ticket lookup, ticket creation, completion, and document polishing."""

import json
import re
import time
from pathlib import Path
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
    complete_document_job,
    create_ticket_record,
    fail_document_job,
    find_duplicate_ticket,
    get_document_job,
    get_employee,
    get_jira_ticket_url,
    lookup_tickets,
    mark_ticket_done,
    sync_ticket_with_jira_key,
)
from src.knowledge.kb_ingestion import hybrid_kb_search
from src.logging.logger import get_logger
from src.model.llm_factory import get_resilient_llm
from src.security.pii_guard import pii_redactor

logger = get_logger("it_ops.tools", settings.log_dir, settings.log_level)

HIGH_CRITICAL_KEYWORDS = (
    "prod",
    "production",
    "critical",
    "fatal",
    "screen stuck",
    "outage",
    "down",
    "crash",
    "kernel panic",
    "data loss",
    "security breach",
    "locked out",
    "urgent",
    "blocker",
    "sev1",
    "p1",
)

HR_KEYWORDS = (
    "leave",
    "vacation",
    "pto",
    "payroll",
    "salary",
    "tax",
    "insurance",
    "benefit",
    "travel",
    "expense",
    "reimbursement",
    "handbook",
    "conduct",
    "onboarding",
    "offboarding",
    "hr",
    "appraisal",
    "transfer",
)


def infer_support_team(text: str) -> Literal["IT", "HR"]:
    """Infers whether a user issue or request belongs to the IT or HR support team."""
    low = (text or "").lower()
    hr_hits = sum(1 for kw in HR_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", low))
    it_hits = sum(
        1
        for kw in (
            "vpn",
            "network",
            "wifi",
            "laptop",
            "hardware",
            "software",
            "install",
            "okta",
            "sso",
            "mfa",
            "email",
            "server",
            "prod",
            "production",
            "screen stuck",
            "bug",
            "error",
        )
        if re.search(rf"\b{re.escape(kw)}\b", low)
    )
    if hr_hits > it_hits:
        return "HR"
    return "IT"


def infer_priority_from_keywords(text: str) -> Literal["Low", "Medium", "High"]:
    """Evaluates issue text for severity keywords and assigns Low, Medium, or High priority."""
    low = (text or "").lower()
    if any(kw in low for kw in HIGH_CRITICAL_KEYWORDS):
        return "High"
    if any(w in low for w in ("slow", "delay", "minor", "question", "inquiry", "when", "how")):
        return "Low"
    return "Medium"


_TICKET_VERB_RE = re.compile(
    r"\b(?:raise|create|open|log|file|submit|make)\b.{0,25}\b(?:ticket|request)\b",
    re.IGNORECASE,
)

_CONCRETE_DETAIL_SIGNALS = (
"error", "failed", "failing", "not working", "isn't working", "broken",
    "unable to", "cannot", "can't", "won't", "issue", "problem", "bug",
    "timeout", "timed out", "disconnect", "dropping", "stuck", "crash", "crashing",
    "frozen", "slow", "denied", "blocked", "critical", "urgent", "outage", "down",
    "403", "401", "500", "502", "503", "504",
    "os", "update", "patch", "upgrade", "macos", "windows", "linux", "iphone", "android",
    "chrome", "okta", "mfa", "vpn", "certificate", "password", "expired",
    "production", "prod", "server", "database", "flows", "accessing",
    "payroll", "leave balance", "reimbursement", "payslip", "salary",
    "laptop", "screen", "wifi", "router", "install", "permission",
    "access denied", "since", "yesterday", "today",
)


def has_concrete_symptom_signal(text: str) -> bool:
    """Returns True when the message contains concrete technical/HR failure symptoms or environment details."""
    low = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not low:
        return False
    return any(sig in low for sig in _CONCRETE_DETAIL_SIGNALS)


def is_vague_ticket_request(text: str) -> bool:
    """Returns True when a user asks to raise/create a ticket without providing concrete symptoms, errors, or context."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return True

    low = cleaned.lower()
    mentions_ticket_creation = bool(_TICKET_VERB_RE.search(cleaned))

    stripped = re.sub(
        r"^(?:hi|hello|hey)?[,\s]*(?:can|could|would|will)?\s*(?:you\s+)?(?:please\s+)?(?:help\s+me\s+(?:to\s+)?)?"
        r"(?:raise|create|open|log|file|submit|make)\s+(?:a\s+|an\s+|new\s+)?"
        r"(?:support\s+|it\s+|hr\s+)?(?:ticket|request)\s*(?:regarding|for|about|on|with)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .?!-")

    substantive_words = [
        w for w in re.findall(r"[a-z0-9\-]+", stripped.lower())
        if w not in {
            "a", "an", "the", "my", "our", "some", "any", "issue", "issues",
            "problem", "problems", "help", "support", "it", "hr", "ticket",
            "request", "please", "with", "for", "regarding", "about", "on", "access"
        }
    ]

    has_concrete_signal = any(sig in low for sig in _CONCRETE_DETAIL_SIGNALS)

    if mentions_ticket_creation and (len(substantive_words) < 3 or not has_concrete_signal):
        return True

    if len(substantive_words) < 2 and not has_concrete_signal:
        return True

    return False


def polish_issue_summary(text: str) -> str:
    """Strips conversational ticket-request filler and polishes grammar into a clean issue statement."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return s
    s = re.sub(
        r"^(?:hi|hello|hey)?[,\s]*(?:can|could|would|will)?\s*(?:you\s+)?(?:please\s+)?(?:help\s+me\s+(?:to\s+)?)?"
        r"(?:raise|create|open|log|file|submit|make)\s+(?:a\s+|an\s+|new\s+)?"
        r"(?:support\s+|it\s+|hr\s+)?(?:ticket|request)(?:\s*(?:regarding|for|about|on|with))?\s*",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip(" .?!-")
    s = re.sub(r"\bfacing issue\b", "facing an issue", s, flags=re.IGNORECASE)
    s = re.sub(r"\bhaving issue\b", "having an issue", s, flags=re.IGNORECASE)
    s = re.sub(r"\baccessing network\b", "accessing the network", s, flags=re.IGNORECASE)
    s = re.sub(r"\baccessing production\b", "accessing the production", s, flags=re.IGNORECASE)
    if s:
        s = s[0].upper() + s[1:]
    return s


def synthesize_ticket_fields(raw_text: str, team: str, priority: str) -> tuple[str, str]:
    """Generates a concise, professional Subject and clean Description using resilient LLM + PII guardrail."""
    clean_fallback = polish_issue_summary(raw_text) or f"{team} Support Request"
    desc_fallback = clean_fallback if clean_fallback.endswith(".") else f"{clean_fallback}."
    subj_fallback = clean_fallback.rstrip(".")[:95]

    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        redacted = pii_redactor.redact(raw_text)
        llm = get_resilient_llm(temperature=0.0)
        resp = llm.invoke([
            SystemMessage(
                content=(
                    "You are an enterprise IT/HR Service Desk triage writer. Rewrite the user's technical or HR problem into:\n"
                    "1. `subject`: A crisp, professional issue title (max 75 chars, Title Case) naming the actual fault/topic "
                    "(e.g., 'Corporate VPN Connection Failure on macOS'). NEVER include words like 'Ticket', 'Request for Ticket', or 'Assistance Raising'.\n"
                    "2. `description`: A clear, 1-2 sentence factual problem statement describing the technical/HR symptom, affected system/OS, and impact. "
                    "NEVER mention that the user asked to raise or create a ticket.\n"
                    'Return strictly valid JSON: {"subject": "...", "description": "..."}.'
                )
            ),
            HumanMessage(content=f"Department: {team} | Priority: {priority}\nUser input: {redacted.redacted_text}"),
        ])
        raw_content = pii_redactor.restore(str(resp.content), redacted.mapping)
        cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content.strip(), flags=re.IGNORECASE)
        parsed = json.loads(cleaned_json)
        subj = str(parsed.get("subject") or subj_fallback).strip().rstrip(".")[:95]
        desc = str(parsed.get("description") or desc_fallback).strip()
        return (subj or subj_fallback), (desc or desc_fallback)
    except Exception:
        return subj_fallback, desc_fallback


def build_agentic_description(employee_id: str, team: str, priority: str, user_summary: str) -> str:
    """Constructs a standardized, structured ticket description from triage metadata."""
    raw_summary = re.sub(
        r"^\[Agentic Triage Summary\].*?Issue Details:\s*",
        "",
        (user_summary or "").strip(),
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    clean = polish_issue_summary(raw_summary) or raw_summary
    if clean and not clean.endswith("."):
        clean += "."
    emp_clean = (employee_id or "").strip().upper()
    dept_prefix = "CORPIT-*" if team == "IT" else "CORPHR-*"
    return (
        f"[Agentic Triage Summary]\n"
        f"- Requester Employee ID: {emp_clean}\n"
        f"- Routed Department: {team} ({dept_prefix})\n"
        f"- Assessed Priority: {priority}\n"
        f"- Issue Details: {clean}"
    )


class KnowledgeSearchInput(BaseModel):
    query: str = Field(..., min_length=2, description="Search keywords or question about IT/HR/company policies")
    top_k: int = Field(default=3, ge=1, le=8, description="Number of top policy chunks to retrieve")


class EmployeeLookupInput(BaseModel):
    employee_id: str = Field(..., min_length=3, description="Employee ID such as EMP0001, EMP0002, or EMP0003")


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


class DocumentPolishInput(BaseModel):
    job_id: str = Field(..., min_length=4, description="Document job ID returned upon upload (e.g., doc-1a2b3c4d)")
    tone_target: str = Field(default="formal_corporate", description="Desired tone: formal_corporate, kb_runbook, or executive_summary")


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


@tool("knowledge_search", args_schema=KnowledgeSearchInput)
def knowledge_search_tool(query: str, top_k: int = 3) -> str:
    """Executes hybrid semantic + keyword retrieval over company policy and troubleshooting documents."""
    t0 = time.perf_counter()
    logger.info(
        "Tool call started: knowledge_search",
        extra={"tool": "knowledge_search", "tool_args": {"query": query, "top_k": top_k}},
    )
    try:
        results = hybrid_kb_search(query=query, top_k=top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Tool call completed: knowledge_search",
            extra={
                "tool": "knowledge_search",
                "tool_status": "success" if results else "empty",
                "latency_ms": latency_ms,
            },
        )
        return json.dumps({
            "found": len(results) > 0,
            "retrieval_mode": "hybrid_cosine_bm25",
            "articles": results,
        })
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.error(
            "Tool call failed: knowledge_search",
            extra={"tool": "knowledge_search", "tool_status": "error", "latency_ms": latency_ms, "error": str(exc)},
            exc_info=True,
        )
        return json.dumps({"found": False, "error": f"Knowledge base search failed: {exc}"})


@tool("employee_lookup", args_schema=EmployeeLookupInput)
def employee_lookup_tool(employee_id: str) -> str:
    """Fetches structured employee directory details (name, email, phone, address, department, role) from SQLite DB."""
    t0 = time.perf_counter()
    clean_emp = (employee_id or "").strip().upper()
    logger.info(
        "Tool call started: employee_lookup",
        extra={"employee_id": clean_emp, "tool": "employee_lookup", "tool_args": {"employee_id": clean_emp}},
    )
    try:
        emp = get_employee(clean_emp)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Tool call completed: employee_lookup",
            extra={
                "employee_id": clean_emp,
                "tool": "employee_lookup",
                "tool_status": "success" if emp else "not_found",
                "latency_ms": latency_ms,
            },
        )
        if not emp:
            return json.dumps({
                "found": False,
                "source": "sqlite_db",
                "message": f"Employee ID '{clean_emp}' was not found in the employee database.",
            })
        return json.dumps({
            "found": True,
            "source": "sqlite_db",
            "employee": emp,
        })
    except Exception as exc:
        logger.error(
            "Tool call failed: employee_lookup",
            extra={"employee_id": clean_emp, "tool": "employee_lookup", "error": str(exc)},
            exc_info=True,
        )
        return json.dumps({"found": False, "source": "sqlite_db", "error": f"Employee lookup failed: {exc}"})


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


@tool("polish_document", args_schema=DocumentPolishInput)
def polish_document_tool(job_id: str, tone_target: str = "formal_corporate") -> str:
    """Runs Plan -> Execute -> Review -> Judge -> Grounding on an uploaded document job to fix spelling, grammar, and clarity."""
    from src.workflows.doc_refiner import run_document_polishing_workflow

    clean_job = (job_id or "").strip()
    job = get_document_job(clean_job)
    if not job:
        return json.dumps({"success": False, "error": f"Document job '{clean_job}' not found."})

    try:
        res = run_document_polishing_workflow(
            job_id=clean_job,
            file_path=Path(job["input_path"]),
            output_path=Path(job["output_path"]),
            tone_target=tone_target,
            employee_id=job.get("employee_id"),
        )
        payload = {
            "edit_plan": res.get("edit_plan", []),
            "judge_score": res.get("judge_score", 0.0),
            "judge_rationale": res.get("judge_rationale", ""),
            "grounding_verified": res.get("grounding_verified", False),
            "grounding_issues": res.get("grounding_issues", []),
            "revision_count": res.get("revision_count", 1),
            "diff_summary": res.get("diff_summary", []),
            "step_trace": res.get("step_trace", []),
            "token_usage_log": res.get("token_usage_log", []),
            "polished_preview": (res.get("current_draft") or "")[:1500],
        }
        complete_document_job(
            job_id=clean_job,
            judge_score=float(res.get("judge_score", 0.0)),
            grounding_verified=bool(res.get("grounding_verified", False)),
            revision_count=int(res.get("revision_count", 1)),
            result_json=json.dumps(payload),
        )
        return json.dumps({
            "success": True,
            "job_id": clean_job,
            "judge_score": payload["judge_score"],
            "grounding_verified": payload["grounding_verified"],
            "changes_count": len(payload["diff_summary"]),
            "download_endpoint": f"/api/v1/documents/{clean_job}/download",
        })
    except Exception as exc:
        fail_document_job(clean_job, str(exc))
        return json.dumps({"success": False, "job_id": clean_job, "error": str(exc)})


TOOLS = [
    knowledge_search_tool,
    employee_lookup_tool,
    ticket_lookup_tool,
    create_ticket_tool,
    complete_ticket_tool,
    polish_document_tool,
]
