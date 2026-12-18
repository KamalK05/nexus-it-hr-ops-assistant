"""JIRA Cloud REST API v3 client for issue creation, lookup, assignment, and status transitions."""

from typing import Any
import httpx
from src.config.config import settings
from src.logging.logger import get_logger
from src.model.llm_factory import call_with_breaker, jira_api_breaker

logger = get_logger("it_ops.jira", settings.log_dir, settings.log_level)


def is_jira_configured() -> bool:
    """Checks whether JIRA integration is enabled and has valid base URL, email, and API token credentials."""
    if not getattr(settings, "jira_enabled", True):
        return False
    return bool(
        (settings.jira_base_url or "").strip().startswith(("http://", "https://"))
        and (settings.jira_email or "").strip()
        and (settings.jira_api_token or "").strip()
    )


def build_jira_browse_url(issue_key: str) -> str:
    """Constructs a direct JIRA Cloud browse URL for a given issue key when JIRA is enabled."""
    if not getattr(settings, "jira_enabled", True):
        return ""
    clean_key = (issue_key or "").strip().upper()
    base = (settings.jira_base_url or "https://kamalkantshrivastava.atlassian.net").strip().rstrip("/")
    return f"{base}/browse/{clean_key}" if clean_key else base


def _get_client() -> httpx.Client:
    """Builds an authenticated ``httpx.Client`` for JIRA REST API v3."""
    base = settings.jira_base_url.strip().rstrip("/")
    return httpx.Client(
        base_url=f"{base}/rest/api/3",
        auth=(settings.jira_email.strip(), settings.jira_api_token.strip()),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=15.0,
    )


def resolve_project_key(support_team: str = "IT") -> str:
    """Resolves the target JIRA project key based on the routed support department."""
    team = (support_team or "IT").strip().upper()
    if team == "IT" and (settings.jira_it_project_key or "").strip():
        return settings.jira_it_project_key.strip()
    if team == "HR" and (settings.jira_hr_project_key or "").strip():
        return settings.jira_hr_project_key.strip()
    return (settings.jira_project_key or "OPS").strip()


def create_jira_issue(
    summary: str,
    description: str,
    support_team: str = "IT",
    category: str = "",
    priority: str = "Medium",
    employee_id: str = "",
    ticket_id: str = "",
) -> dict[str, Any]:
    """Creates an issue in JIRA Cloud when enabled, or returns a skipped result in DB-only mode."""
    if not is_jira_configured():
        mode_reason = (
            "JIRA integration is disabled (JIRA_ENABLED=false); ticket saved in local SQLite DB only."
            if not getattr(settings, "jira_enabled", True)
            else "JIRA Cloud credentials not configured; ticket saved in local SQLite DB only."
        )
        logger.info(
            mode_reason,
            extra={
                "employee_id": employee_id or None,
                "ticket_id": ticket_id or None,
                "support_team": support_team,
            },
        )
        return {"enabled": False, "created": False, "message": mode_reason}

    project_key = resolve_project_key(support_team)
    issue_type = (settings.jira_issue_type or "Task").strip()
    clean_summary = (summary or "").strip()[:250] or "Support Ticket"
    clean_desc = (description or "").strip() or clean_summary

    def _build_adf_description(display_tid: str) -> dict[str, Any]:
        header_lines = [
            f"Ticket ID: {display_tid}" if display_tid else "",
            f"Employee ID: {employee_id.strip().upper()}" if (employee_id or "").strip() else "",
            f"Support Team: {support_team} | Category: {category or 'General Support'} | Priority: {priority}",
        ]
        blocks = [ln for ln in header_lines if ln] + [ln for ln in clean_desc.splitlines() if ln.strip()]
        return {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": line}],
                }
                for line in blocks
            ],
        }

    initial_tid = (ticket_id or "").strip().upper()
    prefix_tag = f"[{initial_tid}] " if initial_tid else ""

    payload: dict[str, Any] = {
        "fields": {
            "project": {"key": project_key},
            "summary": f"{prefix_tag}{clean_summary}"[:250],
            "issuetype": {"name": issue_type},
            "description": _build_adf_description(initial_tid),
        }
    }

    try:
        with _get_client() as client:
            resp = call_with_breaker(jira_api_breaker, client.post, "/issue", json=payload)
            resp.raise_for_status()
            data = resp.json()
            key = (data.get("key") or "").strip().upper()
            browse_url = build_jira_browse_url(key) if key else ""
            display_key = key or initial_tid
            if key and display_key and not clean_summary.startswith(f"[{display_key}]"):
                prefixed_summary = f"[{display_key}] {clean_summary}"[:250]
                try:
                    put_resp = call_with_breaker(
                        jira_api_breaker,
                        client.put,
                        f"/issue/{key}",
                        json={
                            "fields": {
                                "summary": prefixed_summary,
                                "description": _build_adf_description(display_key),
                            }
                        },
                    )
                    put_resp.raise_for_status()
                except Exception as put_exc:
                    logger.warning(
                        "Created JIRA issue but failed to apply [KEY] prefix",
                        extra={"jira_issue_key": key, "error": str(put_exc)},
                    )
            logger.info(
                "Created JIRA issue",
                extra={
                    "employee_id": employee_id or None,
                    "ticket_id": ticket_id or key,
                    "jira_issue_key": key,
                    "support_team": support_team,
                },
            )
            return {
                "enabled": True,
                "created": True,
                "key": key,
                "id": data.get("id", ""),
                "project_key": project_key,
                "browse_url": browse_url,
            }
    except Exception as exc:
        logger.error(
            "Failed creating JIRA issue",
            extra={
                "employee_id": employee_id or None,
                "ticket_id": ticket_id or None,
                "support_team": support_team,
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
            exc_info=True,
        )
        return {"enabled": True, "created": False, "project_key": project_key, "error": str(exc)}


def get_jira_issue(issue_key: str) -> dict[str, Any]:
    """Fetches live status, priority, assignee, and browse URL for a JIRA issue key."""
    if not is_jira_configured():
        return {"enabled": False, "found": False, "message": "JIRA integration disabled or not configured."}
    clean_key = (issue_key or "").strip().upper()
    if not clean_key:
        return {"enabled": True, "found": False, "message": "Missing JIRA issue key."}
    try:
        with _get_client() as client:
            resp = call_with_breaker(jira_api_breaker, client.get, f"/issue/{clean_key}")
            if resp.status_code == 404:
                return {"enabled": True, "found": False, "key": clean_key, "message": f"JIRA issue {clean_key} not found."}
            resp.raise_for_status()
            data = resp.json()
            fields = data.get("fields", {})
            return {
                "enabled": True,
                "found": True,
                "key": data.get("key", clean_key),
                "summary": fields.get("summary") or "",
                "status": ((fields.get("status") or {}).get("name")) or "Unknown",
                "priority": ((fields.get("priority") or {}).get("name")) or "Medium",
                "assignee": ((fields.get("assignee") or {}).get("displayName")) or "Unassigned",
                "browse_url": build_jira_browse_url(data.get("key", clean_key)),
            }
    except Exception as exc:
        logger.error(
            "Failed fetching JIRA issue",
            extra={"ticket_id": clean_key, "jira_issue_key": clean_key, "error": str(exc), "error_type": type(exc).__name__},
            exc_info=True,
        )
        return {"enabled": True, "found": False, "key": clean_key, "error": str(exc)}


def transition_jira_issue(issue_key: str, target_status: str = "In Progress") -> dict[str, Any]:
    """Transitions a JIRA Cloud issue to the requested workflow status when JIRA is active."""
    if not is_jira_configured() or not issue_key:
        return {"updated": False, "skipped": True, "reason": "JIRA disabled/not configured or missing issue_key"}

    clean_key = issue_key.strip().upper()
    desired = target_status.strip().lower()
    try:
        with _get_client() as client:
            t_resp = call_with_breaker(jira_api_breaker, client.get, f"/issue/{clean_key}/transitions")
            t_resp.raise_for_status()
            transitions = t_resp.json().get("transitions", [])

            matched = next(
                (
                    t for t in transitions
                    if desired in str(t.get("name", "")).lower()
                    or desired in str((t.get("to") or {}).get("name", "")).lower()
                ),
                None,
            )
            if not matched:
                available = [t.get("name") for t in transitions]
                msg = f"No transition matching '{target_status}' for {clean_key}. Available: {available}"
                logger.warning(msg, extra={"ticket_id": clean_key, "jira_issue_key": clean_key})
                return {"updated": False, "key": clean_key, "error": msg}

            post_resp = call_with_breaker(
                jira_api_breaker,
                client.post,
                f"/issue/{clean_key}/transitions",
                json={"transition": {"id": matched["id"]}},
            )
            post_resp.raise_for_status()
            logger.info(
                "Transitioned JIRA issue status",
                extra={"ticket_id": clean_key, "jira_issue_key": clean_key},
            )
            return {"updated": True, "key": clean_key, "status": target_status, "transition_id": matched["id"]}
    except Exception as exc:
        logger.error(
            "Failed transitioning JIRA issue",
            extra={"ticket_id": clean_key, "jira_issue_key": clean_key, "error": str(exc), "error_type": type(exc).__name__},
            exc_info=True,
        )
        return {"updated": False, "key": clean_key, "error": str(exc)}


def find_jira_user_account_id(query: str) -> str | None:
    """Looks up a JIRA Cloud user ``accountId`` matching an email address or display name."""
    if not is_jira_configured() or not (query or "").strip():
        return None
    try:
        with _get_client() as client:
            resp = call_with_breaker(jira_api_breaker, client.get, "/user/search", params={"query": query.strip()})
            resp.raise_for_status()
            users = resp.json() or []
            if users:
                return users[0].get("accountId")
    except Exception as exc:
        logger.warning(
            "JIRA user lookup failed",
            extra={"error": str(exc), "error_type": type(exc).__name__},
        )
    return None


def assign_jira_issue(issue_key: str, account_id: str | None) -> dict[str, Any]:
    """Assigns a JIRA Cloud issue to the specified user ``accountId`` when JIRA is enabled."""
    if not is_jira_configured() or not issue_key:
        return {"assigned": False, "skipped": True, "reason": "JIRA disabled/not configured or missing issue_key"}
    if not account_id:
        return {"assigned": False, "skipped": True, "reason": "No jira_account_id mapped for agent"}

    clean_key = issue_key.strip().upper()
    try:
        with _get_client() as client:
            resp = call_with_breaker(
                jira_api_breaker,
                client.put,
                f"/issue/{clean_key}/assignee",
                json={"accountId": account_id.strip()},
            )
            resp.raise_for_status()
            logger.info(
                "Assigned JIRA issue",
                extra={"ticket_id": clean_key, "jira_issue_key": clean_key, "assignee_id": account_id},
            )
            return {"assigned": True, "key": clean_key, "account_id": account_id}
    except Exception as exc:
        logger.error(
            "Failed assigning JIRA issue",
            extra={"ticket_id": clean_key, "jira_issue_key": clean_key, "assignee_id": account_id, "error": str(exc), "error_type": type(exc).__name__},
            exc_info=True,
        )
        return {"assigned": False, "key": clean_key, "error": str(exc)}
