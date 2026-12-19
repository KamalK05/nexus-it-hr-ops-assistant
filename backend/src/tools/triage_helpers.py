"""Pure triage classification, vague-request detection, and LLM ticket-field synthesis helpers."""

import json
import re
from typing import Literal

from src.model.llm_factory import get_resilient_llm
from src.security.pii_guard import pii_redactor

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