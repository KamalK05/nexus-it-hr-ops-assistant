"""LangGraph node implementations for context loading, decision routing, and tool event recording."""

import json
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from src.agents.helpers import (
    _append_step,
    _build_jira_description,
    _estimate_tokens,
    _extract_employee_id,
    _extract_ticket_id,
    _format_kb_response,
    _is_assigned_tickets_request,
    _is_completion_request,
    _is_employee_details_request,
    _is_informational_query,
    _is_pure_policy_query,
    _is_unresolved_issue_query,
    _parse_yes_no,
    _select_model_window,
)
from src.agents.prompts import SYSTEM_PROMPT
from src.config.config import settings
from src.database.db import get_employee, lookup_tickets
from src.knowledge.kb_ingestion import hybrid_kb_search
from src.logging.logger import get_logger
from src.model.llm_factory import get_resilient_llm
from src.model.state import AssistantState
from src.security.pii_guard import pii_redactor
from src.tools import (
    TOOLS,
    _TICKET_VERB_RE,
    complete_ticket_tool,
    create_ticket_tool,
    employee_lookup_tool,
    has_concrete_symptom_signal,
    infer_priority_from_keywords,
    infer_support_team,
    is_vague_ticket_request,
    polish_issue_summary,
    synthesize_ticket_fields,
)

logger = get_logger("it_ops.graph", settings.log_dir, settings.log_level)

def context_and_intent_node(state: AssistantState, config: RunnableConfig) -> dict[str, Any]:
    thread_id = config.get("configurable", {}).get("thread_id", "unknown")
    employee_id = state.get("employee_id")
    employee_profile = state.get("employee_profile")

    latest_text = ""
    for msg in reversed(state.get("messages", [])):
        if getattr(msg, "type", None) == "human" and isinstance(msg.content, str):
            latest_text = msg.content
            found_id = _extract_employee_id(msg.content)
            if found_id:
                employee_id = found_id
                employee_profile = get_employee(found_id)
            break

    if employee_id and not employee_profile:
        employee_profile = get_employee(employee_id)

    logger.info(
        "Context and intent prepared",
        extra={"employee_id": employee_id, "thread_id": thread_id, "node": "context_and_intent"},
    )
    steps = _append_step(
        state.get("flow_steps", []),
        "Context & Intent",
        f"Processed input for {employee_id or 'unidentified employee'}",
        employee_id,
    )
    return {
        "employee_id": employee_id,
        "employee_profile": employee_profile,
        "flow_steps": steps,
        "error_message": None,
        "_latest_human_text": latest_text,
    }


def agent_decision_node(state: AssistantState, config: RunnableConfig) -> dict[str, Any]:
    thread_id = config.get("configurable", {}).get("thread_id", "unknown")
    latest_text = state.get("_latest_human_text") or ""
    for msg in reversed(state.get("messages", [])):
        if getattr(msg, "type", None) == "human" and isinstance(msg.content, str):
            latest_text = msg.content
            break

    emp_id = state.get("employee_id")
    pending_esc = dict(state.get("pending_escalation") or {})
    pending_comp = dict(state.get("pending_completion") or {})
    pending_lookup = dict(state.get("pending_assigned_lookup") or {})
    steps = list(state.get("flow_steps", []))
    token_log = list(state.get("token_usage_log", []))
    tool_events = list(state.get("tool_events", []))

    if pending_esc and (
        _is_completion_request(latest_text)
        or _is_assigned_tickets_request(latest_text)
        or _is_employee_details_request(latest_text)
        or _is_pure_policy_query(latest_text)
        or _is_informational_query(latest_text)
    ):
        pending_esc = {}

    if pending_comp and (
        _is_assigned_tickets_request(latest_text)
        or _is_employee_details_request(latest_text)
    ):
        pending_comp = {}

    if pending_lookup and (
        _is_completion_request(latest_text)
        or _is_employee_details_request(latest_text)
        or _is_pure_policy_query(latest_text)
        or _is_informational_query(latest_text)
        or is_vague_ticket_request(latest_text)
    ):
        pending_lookup = {}

    # --- FLOW A: Ticket Completion ('Done') ---
    if pending_comp:
        stage = pending_comp.get("stage")
        tid = pending_comp.get("ticket_id") or _extract_ticket_id(latest_text)
        confirmed_emp = _extract_employee_id(latest_text)

        if stage == "awaiting_ids":
            if tid:
                pending_comp["ticket_id"] = tid
            if confirmed_emp:
                pending_comp["confirmed_employee_id"] = confirmed_emp
                emp_id = confirmed_emp

            if not pending_comp.get("ticket_id") or not pending_comp.get("confirmed_employee_id"):
                missing = []
                if not pending_comp.get("ticket_id"):
                    missing.append("Ticket ID (e.g., `CORPIT-1001` or `CORPHR-1001`)")
                if not pending_comp.get("confirmed_employee_id"):
                    missing.append("your Employee ID (e.g., `EMP0001`)")
                reply = (
                    "To move the ticket to **Done**, please provide "
                    + " and ".join(missing)
                    + " so I can double-confirm your Employee ID against the ticket."
                )
                steps = _append_step(steps, "Completion Verification", "Requested Ticket ID / Employee ID", emp_id)
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(reply), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(reply), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=reply)],
                    "employee_id": emp_id,
                    "pending_completion": pending_comp,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "completion_awaiting_ids",
                }

            matches = lookup_tickets(ticket_id=pending_comp["ticket_id"])
            if not matches:
                fail_msg = (
                    f"I couldn't find ticket **`{pending_comp['ticket_id']}`** in our records. "
                    "Please check the Ticket ID and let me know if you'd like to try again."
                )
                steps = _append_step(steps, "Completion Check", "Ticket ID not found", pending_comp["confirmed_employee_id"])
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(fail_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(fail_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=fail_msg)],
                    "employee_id": pending_comp["confirmed_employee_id"],
                    "pending_completion": None,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "completion_failed_not_found",
                }

            tk = matches[0]
            associated_ids = {
                str(tk.get("employee_id") or "").strip().upper(),
                str(tk.get("assigned_to") or "").strip().upper(),
            } - {""}
            if pending_comp["confirmed_employee_id"] not in associated_ids:
                fail_msg = (
                    f"Employee ID **`{pending_comp['confirmed_employee_id']}`** does not match ticket "
                    f"**`{tk['ticket_id']}`**. Verification failed, so no changes were made to the ticket status. "
                    "Please verify your Employee ID and Ticket ID independently."
                )
                steps = _append_step(steps, "Completion Check", "Employee ID mismatch; stopped", pending_comp["confirmed_employee_id"])
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(fail_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(fail_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=fail_msg)],
                    "employee_id": pending_comp["confirmed_employee_id"],
                    "pending_completion": None,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "completion_failed_mismatch",
                }

            current_status = str(tk.get("status") or "").strip()
            if current_status.lower() != "in progress":
                steps = _append_step(
                    steps,
                    "Ticket Status Gate",
                    f"Blocked completion for {tk['ticket_id']} (status is '{current_status}', not 'In Progress')",
                    pending_comp["confirmed_employee_id"],
                )
                blocked_msg = (
                    f"Ticket **`{tk['ticket_id']}`** is currently **`{current_status}`** and cannot be moved to **Done** yet. "
                    "It must first be assigned and moved to **`In Progress`** before it can be marked **Done**."
                )
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(blocked_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(blocked_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=blocked_msg)],
                    "employee_id": pending_comp["confirmed_employee_id"],
                    "pending_completion": None,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "ticket_complete_blocked_status",
                }

            pending_comp["stage"] = "awaiting_yes_no"
            pending_comp["ticket_summary"] = tk
            confirm_prompt = (
                f"I verified Employee ID **`{pending_comp['confirmed_employee_id']}`** for ticket **`{tk['ticket_id']}`**:\n"
                f"- **Subject:** {tk['subject']}\n"
                f"- **Team & Priority:** {tk['support_team']} | {tk['priority']}\n"
                f"- **Current Status:** `{tk['status']}`\n"
                f"- **JIRA Link:** [{tk['ticket_id']}]({tk['jira_url']})\n\n"
                f"Would you like me to move ticket **`{tk['ticket_id']}`** to **Done**? (**Yes** / **No**)"
            )
            steps = _append_step(steps, "Completion Confirmation", f"Prompted Yes/No for {tk['ticket_id']}", pending_comp["confirmed_employee_id"])
            token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(confirm_prompt), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(confirm_prompt), "latency_ms": 0.0})
            return {
                "messages": [AIMessage(content=confirm_prompt)],
                "employee_id": pending_comp["confirmed_employee_id"],
                "pending_completion": pending_comp,
                "token_usage_log": token_log[-30:],
                "flow_steps": steps,
                "last_intent": "completion_awaiting_yes_no",
            }

        if stage == "awaiting_yes_no":
            yn = _parse_yes_no(latest_text)
            if yn is False:
                cancel_msg = (
                    f"Understood—ticket **`{pending_comp['ticket_id']}`** was left unchanged. "
                    "Let me know whenever you're ready!"
                )
                steps = _append_step(steps, "Completion Cancelled", f"User declined Done for {pending_comp['ticket_id']}", pending_comp.get("confirmed_employee_id"))
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(cancel_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(cancel_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=cancel_msg)],
                    "pending_completion": None,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "completion_cancelled",
                }
            if yn is True:
                raw_out = complete_ticket_tool.invoke({
                    "ticket_id": pending_comp["ticket_id"],
                    "employee_id": pending_comp["confirmed_employee_id"],
                })
                parsed = json.loads(raw_out)
                tool_events.append({
                    "tool_name": "complete_ticket",
                    "tool_call_id": f"comp-{int(time.time() * 1000)}",
                    "payload": parsed,
                })
                step_detail = (
                    f"Moved {pending_comp['ticket_id']} to Done"
                    if parsed.get("completed")
                    else f"Blocked/failed Done transition for {pending_comp['ticket_id']}: {parsed.get('reason', 'error')}"
                )
                steps = _append_step(steps, "complete_ticket", step_detail, pending_comp.get("confirmed_employee_id"))
                out_msg = parsed.get("message", f"Ticket `{pending_comp['ticket_id']}` moved to Done.")
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(out_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(out_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=out_msg)],
                    "pending_completion": None,
                    "tool_events": tool_events[-25:],
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "completion_done" if parsed.get("completed") else "completion_blocked",
                }
            prompt = f"Please reply with **Yes** or **No** to confirm moving **`{pending_comp['ticket_id']}`** to **Done**."
            token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt), "latency_ms": 0.0})
            return {
                "messages": [AIMessage(content=prompt)],
                "pending_completion": pending_comp,
                "token_usage_log": token_log[-30:],
                "flow_steps": steps,
                "last_intent": "completion_awaiting_yes_no",
            }

    if _is_completion_request(latest_text):
        tid = _extract_ticket_id(latest_text)
        comp_state = {
            "stage": "awaiting_ids",
            "ticket_id": tid,
            "confirmed_employee_id": None,
        }
        prompt_parts = ["I can help move your completed ticket to **Done**."]
        if not tid:
            prompt_parts.append("Please share the **Ticket ID** (e.g., `CORPIT-1001` or `CORPHR-1001`)")
        prompt_parts.append("and **confirm your Employee ID** so I can verify it against the ticket.")
        steps = _append_step(steps, "Completion Initiated", "Started ticket Done verification", emp_id)
        joined = " ".join(prompt_parts)
        token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(joined), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(joined), "latency_ms": 0.0})
        return {
            "messages": [AIMessage(content=joined)],
            "pending_completion": comp_state,
            "token_usage_log": token_log[-30:],
            "flow_steps": steps,
            "last_intent": "completion_start",
        }

    # --- FLOW A2: Fetch Tickets Assigned to Employee ---
    if pending_lookup or (_is_assigned_tickets_request(latest_text) and not _extract_ticket_id(latest_text)):
        explicit_emp = _extract_employee_id(latest_text)
        target_lookup_emp = explicit_emp
        if not target_lookup_emp:
            steps = _append_step(steps, "Ticket Lookup Verification", "Requested Employee ID for assigned tickets", emp_id)
            return {
                "messages": [
                    AIMessage(
                        content="Please provide your **Employee ID** (e.g., `EMP0001`, `EMP0002`, or `EMP0003`) so I can fetch only the tickets assigned to that Employee ID."
                    )
                ],
                "pending_assigned_lookup": {"stage": "awaiting_employee_id"},
                "flow_steps": steps,
                "last_intent": "assigned_lookup_need_employee_id",
            }

        emp_rec = get_employee(target_lookup_emp)
        if not emp_rec:
            steps = _append_step(steps, "Ticket Lookup Verification", f"Invalid Employee ID {target_lookup_emp}", target_lookup_emp)
            return {
                "messages": [
                    AIMessage(
                        content=f"Employee ID **`{target_lookup_emp}`** was not found. Please provide a valid Employee ID."
                    )
                ],
                "pending_assigned_lookup": {"stage": "awaiting_employee_id"},
                "flow_steps": steps,
                "last_intent": "assigned_lookup_invalid_employee_id",
            }

        assigned_tickets = lookup_tickets(assigned_to=target_lookup_emp)
        tool_events.append({
            "tool_name": "ticket_lookup",
            "tool_call_id": f"lookup-assigned-{int(time.time() * 1000)}",
            "payload": {
                "found": len(assigned_tickets) > 0,
                "lookup_mode": "assigned_to",
                "employee": emp_rec,
                "tickets": assigned_tickets,
            },
        })
        steps = _append_step(
            steps,
            "ticket_lookup",
            f"Fetched {len(assigned_tickets)} ticket(s) assigned to {target_lookup_emp}",
            target_lookup_emp,
        )

        if not assigned_tickets:
            msg = f"No tickets are currently assigned to Employee ID **`{target_lookup_emp}`** ({emp_rec['full_name']})."
        else:
            lines = [
                f"Here are the tickets assigned to Employee ID **`{target_lookup_emp}`** ({emp_rec['full_name']}):"
            ]
            for idx, tk in enumerate(assigned_tickets, 1):
                lines.append(
                    f"{idx}. **Ticket ID:** [{tk['ticket_id']}]({tk['jira_url']})\n"
                    f"   - **Support Team:** {tk['support_team']}\n"
                    f"   - **Priority:** {tk['priority']}\n"
                    f"   - **Subject:** {tk['subject']}\n"
                    f"   - **Status:** {tk['status']}\n"
                    f"   - **Assigned To:** {tk.get('assignee_name') or 'Unassigned'} ({tk.get('assigned_to') or 'N/A'})"
                )
            msg = "\n".join(lines)

        token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(msg), "latency_ms": 0.0})
        return {
            "messages": [AIMessage(content=msg)],
            "employee_id": target_lookup_emp,
            "employee_profile": emp_rec,
            "pending_assigned_lookup": None,
            "tool_events": tool_events[-25:],
            "token_usage_log": token_log[-30:],
            "flow_steps": steps,
            "last_intent": "assigned_tickets_fetched",
        }

    # --- FLOW B: Guided Troubleshooting -> Auto Ticket Creation ---
    if pending_esc:
        stage = pending_esc.get("stage")
        if stage == "awaiting_yes_no":
            yn = _parse_yes_no(latest_text)
            if yn is False:
                steps = _append_step(steps, "Troubleshooting Resolved", "User indicated issue does not need ticket", emp_id)
                resolved_msg = "Glad to hear it! Let me know if anything else comes up."
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(resolved_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(resolved_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=resolved_msg)],
                    "pending_escalation": None,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "escalation_declined",
                }
            if yn is True:
                initial_issue = (pending_esc.get("initial_query") or "").strip()
                has_usable_issue = (
                    len(initial_issue) >= 6
                    and _parse_yes_no(initial_issue) is None
                    and not is_vague_ticket_request(initial_issue)
                    and not _is_informational_query(initial_issue)
                    and has_concrete_symptom_signal(initial_issue)
                )
                if emp_id and has_usable_issue:
                    pending_esc["employee_id"] = emp_id
                    pending_esc["stage"] = "awaiting_description"
                    steps = _append_step(steps, "Employee ID Confirmed", f"Using Employee ID {emp_id} with prior issue context", emp_id)
                    latest_text = initial_issue
                    stage = "awaiting_description"
                elif emp_id:
                    pending_esc["employee_id"] = emp_id
                    pending_esc["stage"] = "awaiting_description"
                    steps = _append_step(steps, "Employee ID Confirmed", f"Using Employee ID {emp_id}", emp_id)
                    prompt_msg = f"Using Employee ID **`{emp_id}`**. Please share a **brief description** of what you're experiencing so I can route and log the ticket automatically."
                    token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                    return {
                        "messages": [AIMessage(content=prompt_msg)],
                        "pending_escalation": pending_esc,
                        "token_usage_log": token_log[-30:],
                        "flow_steps": steps,
                        "last_intent": "escalation_need_description",
                    }
                else:
                    pending_esc["stage"] = "awaiting_employee_id"
                    steps = _append_step(steps, "Requesting Employee ID", "Asked user for Employee ID", None)
                    prompt_msg = "I'll create a support ticket for you. First, what is your **Employee ID** (e.g., `EMP0001`)?"
                    token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                    return {
                        "messages": [AIMessage(content=prompt_msg)],
                        "pending_escalation": pending_esc,
                        "token_usage_log": token_log[-30:],
                        "flow_steps": steps,
                        "last_intent": "escalation_need_employee_id",
                    }
            else:
                prompt_msg = "If the issue still persists and needs further troubleshooting or a ticket, please reply **Yes** or **No**."
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=prompt_msg)],
                    "pending_escalation": pending_esc,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "escalation_awaiting_yes_no",
                }

        if stage == "awaiting_employee_id":
            found_id = _extract_employee_id(latest_text)
            if not found_id:
                prompt_msg = "Please provide a valid **Employee ID** (such as `EMP0001`, `EMP0002`, or `EMP0003`)."
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=prompt_msg)],
                    "pending_escalation": pending_esc,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "escalation_need_employee_id",
                }
            emp_rec = get_employee(found_id)
            if not emp_rec:
                prompt_msg = f"Employee ID **`{found_id}`** was not found. Please enter a valid Employee ID."
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=prompt_msg)],
                    "pending_escalation": pending_esc,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "escalation_invalid_employee_id",
                }
            emp_id = found_id
            pending_esc["employee_id"] = emp_id
            pending_esc["stage"] = "awaiting_description"
            steps = _append_step(steps, "Employee ID Verified", f"Verified {emp_id}", emp_id)
            initial_issue = (pending_esc.get("initial_query") or "").strip()
            has_usable_issue = (
                len(initial_issue) >= 6
                and _parse_yes_no(initial_issue) is None
                and not is_vague_ticket_request(initial_issue)
                and not _is_informational_query(initial_issue)
                and has_concrete_symptom_signal(initial_issue)
            )
            if has_usable_issue:
                latest_text = initial_issue
                stage = "awaiting_description"
            else:
                topic_hint = polish_issue_summary(initial_issue)
                hint_clause = f" regarding **{topic_hint}**" if topic_hint and len(topic_hint) >= 3 else ""
                prompt_msg = (
                    f"Thanks, **`{emp_id}`**. Before I create a ticket{hint_clause}, I need a bit more context so an engineer can act on it:\n"
                    "- **What is failing or happening?** (e.g., VPN fails to connect, authentication timeout, certificate error)\n"
                    "- **Environment / Error details:** (e.g., macOS/Windows, exact error message, or when it started)"
                )
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=prompt_msg)],
                    "employee_id": emp_id,
                    "employee_profile": emp_rec,
                    "pending_escalation": pending_esc,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "escalation_need_description",
                }

        if stage == "awaiting_description":
            explicit_emp = _extract_employee_id(latest_text)
            active_emp = explicit_emp or pending_esc.get("employee_id") or emp_id
            if explicit_emp:
                emp_id = explicit_emp
            if not active_emp:
                pending_esc["stage"] = "awaiting_employee_id"
                prompt_msg = "Please provide your **Employee ID** first."
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=prompt_msg)],
                    "pending_escalation": pending_esc,
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "escalation_need_employee_id",
                }

            init_q = (pending_esc.get("initial_query") or "").strip()
            issue_text = latest_text.strip()
            if (
                _parse_yes_no(issue_text) is not None
                or is_vague_ticket_request(issue_text)
                or _is_informational_query(issue_text)
                or not has_concrete_symptom_signal(issue_text)
            ):
                if (
                    len(init_q) >= 6
                    and _parse_yes_no(init_q) is None
                    and not is_vague_ticket_request(init_q)
                    and not _is_informational_query(init_q)
                    and has_concrete_symptom_signal(init_q)
                ):
                    issue_text = init_q
                else:
                    prompt_msg = (
                        "Could you share a few concrete details about the issue (for example, what is not working, "
                        "any error message, or the affected device/application) so I can log a clear ticket?"
                    )
                    token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(prompt_msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(prompt_msg), "latency_ms": 0.0})
                    return {
                        "messages": [AIMessage(content=prompt_msg)],
                        "employee_id": active_emp,
                        "pending_escalation": pending_esc,
                        "token_usage_log": token_log[-30:],
                        "flow_steps": steps,
                        "last_intent": "escalation_need_description",
                    }

            combined_context = issue_text if init_q.lower() == issue_text.lower() else f"{init_q} {issue_text}".strip()
            decided_team = infer_support_team(combined_context)
            decided_priority = infer_priority_from_keywords(combined_context)
            clean_subject, clean_desc = synthesize_ticket_fields(issue_text, decided_team, decided_priority)
            category_name = (
                "VPN & Network"
                if "vpn" in combined_context.lower()
                else ("Leave & Attendance" if decided_team == "HR" else "General Support")
            )
            structured_desc = _build_jira_description(
                employee_id=active_emp,
                support_team=decided_team,
                priority=decided_priority,
                issue_details=clean_desc,
                category=category_name,
            )

            raw_res = create_ticket_tool.invoke({
                "employee_id": active_emp,
                "support_team": decided_team,
                "category": category_name,
                "priority": decided_priority,
                "subject": clean_subject,
                "description": structured_desc,
            })
            parsed = json.loads(raw_res)
            tool_events.append({
                "tool_name": "create_ticket",
                "tool_call_id": f"auto-tk-{int(time.time() * 1000)}",
                "payload": parsed,
            })
            steps = _append_step(
                steps,
                "create_ticket",
                f"Auto-created {decided_team} ticket (Priority: {decided_priority})",
                active_emp,
            )

            if parsed.get("created"):
                tk = parsed["ticket"]
                display_desc = tk.get("description") or structured_desc
                msg = (
                    f"I've triaged and created your **{decided_team}** support ticket:\n"
                    f"- **Ticket ID:** **`{tk['ticket_id']}`**\n"
                    f"- **Subject:** {tk.get('subject') or clean_subject}\n"
                    f"- **Department & Priority:** `{decided_team}` (`{'CORPIT-*' if decided_team == 'IT' else 'CORPHR-*'}`) • `{decided_priority}`\n"
                    f"- **Employee ID:** `{active_emp}`\n"
                    f"- **Description:** {display_desc}\n"
                    f"- **JIRA Link:** [{tk['ticket_id']}]({tk['jira_url']})"
                )
                token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(msg), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(msg), "latency_ms": 0.0})
                return {
                    "messages": [AIMessage(content=msg)],
                    "employee_id": active_emp,
                    "pending_escalation": None,
                    "last_created_ticket": tk,
                    "tool_events": tool_events[-25:],
                    "token_usage_log": token_log[-30:],
                    "flow_steps": steps,
                    "last_intent": "ticket_auto_created",
                }

            err_txt = parsed.get("message") or parsed.get("error") or "Could not create ticket."
            token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(err_txt), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(err_txt), "latency_ms": 0.0})
            return {
                "messages": [AIMessage(content=err_txt)],
                "employee_id": active_emp,
                "pending_escalation": None,
                "tool_events": tool_events[-25:],
                "token_usage_log": token_log[-30:],
                "flow_steps": steps,
                "last_intent": "ticket_creation_failed",
            }

    if _is_employee_details_request(latest_text) and not _extract_ticket_id(latest_text):
        target_emp = _extract_employee_id(latest_text)
        if not target_emp:
            reply = "Please provide the **Employee ID** (e.g., `EMP0001`, `EMP0002`, or `EMP0003`) whose details you want to fetch from the database."
            return {"messages": [AIMessage(content=reply)], "flow_steps": steps, "last_intent": "employee_lookup_need_id"}

        raw_emp = employee_lookup_tool.invoke({"employee_id": target_emp})
        parsed_emp = json.loads(raw_emp)
        tool_events.append({
            "tool_name": "employee_lookup",
            "tool_call_id": f"emp-{int(time.time() * 1000)}",
            "payload": parsed_emp,
        })
        steps = _append_step(steps, "employee_lookup", f"Fetched SQLite profile for {target_emp}", target_emp)
        if not parsed_emp.get("found"):
            msg = parsed_emp.get("message") or f"Employee ID **`{target_emp}`** was not found in the database."
        else:
            e = parsed_emp["employee"]
            msg = (
                f"Here are the employee details from the database for **`{e['employee_id']}`**:\n"
                f"- **Full Name:** {e['full_name']}\n"
                f"- **Email:** {e['email']}\n"
                f"- **Phone Number:** {e.get('phone_number') or 'N/A'}\n"
                f"- **Address:** {e.get('address') or 'N/A'}\n"
                f"- **Department & Role:** {e['department']} — {e['role_title']}\n"
                f"- **Office Location:** {e['location']}\n"
                f"- **Support Specialist:** {'Yes' if e.get('is_support_agent') else 'No'} | "
                f"**Working Today:** {'Yes' if e.get('is_working_today') else 'No'}"
            )
        return {
            "messages": [AIMessage(content=msg)],
            "employee_id": target_emp,
            "employee_profile": parsed_emp.get("employee"),
            "tool_events": tool_events[-25:],
            "flow_steps": steps,
            "last_intent": "employee_lookup_completed",
        }

    # --- DIRECT TICKET CREATION REQUEST ---
    if (
        (is_vague_ticket_request(latest_text) or (_TICKET_VERB_RE.search(latest_text) and not _is_informational_query(latest_text)))
        and not _extract_ticket_id(latest_text)
        and not _is_completion_request(latest_text)
        and not _is_assigned_tickets_request(latest_text)
    ):
        has_concrete_details = not is_vague_ticket_request(latest_text) and has_concrete_symptom_signal(latest_text)
        topic_hint = polish_issue_summary(latest_text)
        hint_clause = f" regarding **{topic_hint}**" if topic_hint and len(topic_hint) >= 3 else ""
        if emp_id and has_concrete_details:
            decided_team = infer_support_team(latest_text)
            decided_priority = infer_priority_from_keywords(latest_text)
            clean_subject, clean_desc = synthesize_ticket_fields(latest_text, decided_team, decided_priority)
            category_name = (
                "VPN & Network"
                if "vpn" in latest_text.lower()
                else ("Leave & Attendance" if decided_team == "HR" else "General Support")
            )
            structured_desc = _build_jira_description(
                employee_id=emp_id,
                support_team=decided_team,
                priority=decided_priority,
                issue_details=clean_desc,
                category=category_name,
            )
            raw_res = create_ticket_tool.invoke({
                "employee_id": emp_id,
                "support_team": decided_team,
                "category": category_name,
                "priority": decided_priority,
                "subject": clean_subject,
                "description": structured_desc,
            })
            parsed = json.loads(raw_res)
            tool_events.append({
                "tool_name": "create_ticket",
                "tool_call_id": f"direct-tk-{int(time.time() * 1000)}",
                "payload": parsed,
            })
            steps = _append_step(
                steps,
                "create_ticket",
                f"Direct-created {decided_team} ticket (Priority: {decided_priority})",
                emp_id,
            )
            if parsed.get("created"):
                tk = parsed["ticket"]
                display_desc = tk.get("description") or structured_desc
                msg = (
                    f"I've triaged and created your **{decided_team}** support ticket:\n"
                    f"- **Ticket ID:** **`{tk['ticket_id']}`**\n"
                    f"- **Subject:** {tk.get('subject') or clean_subject}\n"
                    f"- **Department & Priority:** `{decided_team}` (`{'CORPIT-*' if decided_team == 'IT' else 'CORPHR-*'}`) • `{decided_priority}`\n"
                    f"- **Employee ID:** `{emp_id}`\n"
                    f"- **Description:** {display_desc}\n"
                    f"- **JIRA Link:** [{tk['ticket_id']}]({tk['jira_url']})"
                )
                return {
                    "messages": [AIMessage(content=msg)],
                    "employee_id": emp_id,
                    "pending_escalation": None,
                    "last_created_ticket": tk,
                    "tool_events": tool_events[-25:],
                    "flow_steps": steps,
                    "last_intent": "ticket_auto_created",
                }
            err_txt = parsed.get("message") or parsed.get("error") or "Could not create ticket."
            return {
                "messages": [AIMessage(content=err_txt)],
                "employee_id": emp_id,
                "pending_escalation": None,
                "tool_events": tool_events[-25:],
                "flow_steps": steps,
                "last_intent": "ticket_creation_failed",
            }
        elif emp_id:
            new_esc = {
                "stage": "awaiting_description",
                "initial_query": latest_text,
                "employee_id": emp_id,
            }
            reply_txt = (
                f"I'd be glad to create a support ticket for you (**`{emp_id}`**). "
                f"Before I create it, could you share the specific details{hint_clause}—such as **what is failing**, "
                "**any error message**, and **your device/OS**—so the ticket has actionable context?"
            )
            steps = _append_step(steps, "Clarifying Ticket Details", "Requested concrete issue details", emp_id)
            return {
                "messages": [AIMessage(content=reply_txt)],
                "pending_escalation": new_esc,
                "flow_steps": steps,
                "last_intent": "escalation_need_description",
            }
        else:
            new_esc = {
                "stage": "awaiting_employee_id",
                "initial_query": latest_text,
                "employee_id": None,
            }
            reply_txt = (
                f"I'll create a support ticket{hint_clause} for you. "
                "First, what is your **Employee ID** (e.g., `EMP0001`)?"
            )
            steps = _append_step(steps, "Requesting Employee ID", "Asked user for Employee ID before details", None)
            return {
                "messages": [AIMessage(content=reply_txt)],
                "pending_escalation": new_esc,
                "flow_steps": steps,
                "last_intent": "escalation_need_employee_id",
            }

    if (_is_unresolved_issue_query(latest_text) or _is_pure_policy_query(latest_text)) and not _extract_ticket_id(latest_text):
        is_issue = _is_unresolved_issue_query(latest_text)
        t_kb = time.perf_counter()
        articles = hybrid_kb_search(query=latest_text, top_k=3)
        kb_latency_ms = round((time.perf_counter() - t_kb) * 1000, 2)
        tool_events.append({
            "tool_name": "knowledge_search",
            "tool_call_id": f"kb-{int(time.time() * 1000)}",
            "payload": {"found": len(articles) > 0, "retrieval_mode": "hybrid_cosine_bm25", "articles": articles},
        })
        logger.info(
            "knowledge_search completed",
            extra={
                "employee_id": emp_id,
                "thread_id": thread_id,
                "node": "agent_decision",
                "tool": "knowledge_search",
                "latency_ms": kb_latency_ms,
            },
        )
        steps = _append_step(steps, "knowledge_search", f"Retrieved {len(articles)} local KB guides", emp_id)

        response_text = _format_kb_response(articles, offer_ticket=is_issue)
        if is_issue:
            new_esc = {
                "stage": "awaiting_yes_no",
                "initial_query": latest_text,
                "employee_id": emp_id,
            }
            token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(response_text), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(response_text), "latency_ms": 0.0})
            return {
                "messages": [AIMessage(content=response_text)],
                "pending_escalation": new_esc,
                "tool_events": tool_events[-25:],
                "token_usage_log": token_log[-30:],
                "flow_steps": steps,
                "last_intent": "troubleshooting_yes_no_prompt",
            }
        token_log.append({"node": "deterministic_workflow", "model": settings.openai_model, "prompt_tokens": _estimate_tokens(latest_text), "completion_tokens": _estimate_tokens(response_text), "total_tokens": _estimate_tokens(latest_text) + _estimate_tokens(response_text), "latency_ms": 0.0})
        return {
            "messages": [AIMessage(content=response_text)],
            "pending_escalation": None,
            "tool_events": tool_events[-25:],
            "token_usage_log": token_log[-30:],
            "flow_steps": steps,
            "last_intent": "policy_lookup_answered",
        }

    mentioned_tid = _extract_ticket_id(latest_text)
    grounded_ticket_ctx = ""
    if mentioned_tid:
        tk_matches = lookup_tickets(ticket_id=mentioned_tid)
        if tk_matches:
            grounded_ticket_ctx = (
                "[Authoritative Ticket Record from SQLite — Do NOT guess or alter assignee/owner IDs]\n"
                + json.dumps(tk_matches[0], default=str)
            )

    settings.validate_runtime()
    t0 = time.perf_counter()
    all_messages = list(state.get("messages", []))
    updated_summary, new_sum_count, window_msgs, sum_token_entry = _select_model_window(
        messages=all_messages,
        existing_summary=state.get("conversation_summary"),
        summarized_count=int(state.get("summarized_message_count") or 0),
        config=config,
    )

    llm = get_resilient_llm(temperature=0.1).bind_tools(TOOLS)
    msgs_with_ctx: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT),
        SystemMessage(content=f"[Session State] Known employee_id: {emp_id or 'None'}"),
    ]
    if grounded_ticket_ctx:
        msgs_with_ctx.append(SystemMessage(content=grounded_ticket_ctx))
    if updated_summary:
        msgs_with_ctx.append(SystemMessage(content=f"[Earlier Summary]\n{updated_summary}"))
    msgs_with_ctx.extend(window_msgs)

    # PII Guardrail: redact outgoing HumanMessage content and restore in AI response
    combined_mapping: dict[str, str] = {}
    scrubbed_msgs: list[Any] = []
    for m in msgs_with_ctx:
        if isinstance(m, HumanMessage) and isinstance(m.content, str):
            r = pii_redactor.redact(m.content)
            combined_mapping.update(r.mapping)
            scrubbed_msgs.append(HumanMessage(content=r.redacted_text))
        else:
            scrubbed_msgs.append(m)

    ai_resp: AIMessage = llm.invoke(scrubbed_msgs, config=config)
    if isinstance(ai_resp.content, str) and combined_mapping:
        ai_resp.content = pii_redactor.restore(ai_resp.content, combined_mapping)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    usage = getattr(ai_resp, "usage_metadata", None) or {}
    resp_meta = getattr(ai_resp, "response_metadata", None) or {}
    legacy_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
    p_tok = int(usage.get("input_tokens") or legacy_usage.get("prompt_tokens") or legacy_usage.get("input_tokens") or 0)
    c_tok = int(usage.get("output_tokens") or legacy_usage.get("completion_tokens") or legacy_usage.get("output_tokens") or 0)
    t_tok = int(usage.get("total_tokens") or legacy_usage.get("total_tokens") or (p_tok + c_tok))

    if sum_token_entry:
        token_log.append(sum_token_entry)
    token_log.append({
        "node": "agent_decision",
        "model": settings.openai_model,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": t_tok,
        "latency_ms": latency_ms,
    })

    logger.info(
        "Agent LLM step completed",
        extra={
            "employee_id": emp_id,
            "thread_id": thread_id,
            "node": "agent_decision",
            "model": settings.openai_model,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": t_tok,
            "latency_ms": latency_ms,
        },
    )

    return {
        "messages": [ai_resp],
        "conversation_summary": updated_summary,
        "summarized_message_count": new_sum_count,
        "token_usage_log": token_log[-30:],
        "flow_steps": steps,
        "last_intent": "tool_call" if getattr(ai_resp, "tool_calls", None) else "direct_response",
    }


def record_tool_events_node(state: AssistantState, config: RunnableConfig) -> dict[str, Any]:
    thread_id = config.get("configurable", {}).get("thread_id", "unknown")
    events = list(state.get("tool_events", []))
    seen_ids = {ev.get("tool_call_id") for ev in events if ev.get("tool_call_id")}
    steps = list(state.get("flow_steps", []))
    emp_id = state.get("employee_id")
    last_created = state.get("last_created_ticket")

    for msg in reversed(state.get("messages", [])):
        if getattr(msg, "type", None) == "human":
            break
        if isinstance(msg, ToolMessage) and msg.tool_call_id not in seen_ids:
            try:
                parsed = json.loads(msg.content) if isinstance(msg.content, str) else {}
            except json.JSONDecodeError:
                parsed = {"raw": msg.content}
            if isinstance(parsed, dict) and parsed.get("created") and parsed.get("ticket"):
                last_created = parsed["ticket"]
            events.append({"tool_name": msg.name, "tool_call_id": msg.tool_call_id, "payload": parsed})
            seen_ids.add(msg.tool_call_id)
            steps = _append_step(steps, msg.name or "tool", f"Executed {msg.name}", emp_id)
            logger.info(
                "Recorded tool output",
                extra={"employee_id": emp_id, "thread_id": thread_id, "node": "record_tool_events", "tool": msg.name},
            )

    return {
        "tool_events": events[-25:],
        "flow_steps": steps,
        "last_created_ticket": last_created,
    }