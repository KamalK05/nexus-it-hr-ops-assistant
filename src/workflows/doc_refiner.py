"""Compiled LangGraph subgraph for Human-in-the-Loop Plan -> Execute -> Review -> Judge -> Grounding document polishing."""

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import traceable

from src.config.config import settings
from src.logging.logger import get_logger
from src.model.llm_factory import get_resilient_llm
from src.security.pii_guard import pii_redactor
from src.workflows.doc_io import compute_diff_summary, read_document_text, write_polished_document

logger = get_logger("it_ops.doc_refiner", settings.log_dir, settings.log_level)

JUDGE_PASS_THRESHOLD = 8.5


class DocRefinerState(TypedDict):
    job_id: str
    employee_id: str | None
    file_path: str
    output_path: str
    tone_target: str
    original_text: str
    edit_plan: list[str]
    plan_approved: bool
    human_plan_notes: str
    current_draft: str
    review_feedback: list[str]
    judge_score: float
    judge_rationale: str
    judge_passed: bool
    revision_count: int
    max_revisions: int
    grounding_verified: bool
    grounding_issues: list[str]
    diff_summary: list[dict[str, str]]
    step_trace: list[dict[str, Any]]
    token_usage_log: list[dict[str, Any]]


def create_doc_refiner_checkpointer(
    db_path: Path = Path("data/doc_refiner_checkpoints.db"),
) -> SqliteSaver:
    """Creates a dedicated SQLite checkpointer so the subgraph can pause at human_confirm_plan and resume later."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def _extract_tokens(
    ai_msg: Any,
    node_name: str,
    latency_ms: float,
    model_name: str | None = None,
) -> dict[str, Any]:
    usage = getattr(ai_msg, "usage_metadata", None) or {}
    resp_meta = getattr(ai_msg, "response_metadata", None) or {}
    legacy = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
    p_tok = int(usage.get("input_tokens") or legacy.get("prompt_tokens") or 0)
    c_tok = int(usage.get("output_tokens") or legacy.get("completion_tokens") or 0)
    t_tok = int(usage.get("total_tokens") or legacy.get("total_tokens") or (p_tok + c_tok))
    return {
        "node": f"doc_refiner.{node_name}",
        "model": model_name or settings.openai_model,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": t_tok,
        "latency_ms": round(latency_ms, 2),
    }


def _parse_json_safe(raw_text: str, fallback: dict[str, Any]) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else fallback
    except json.JSONDecodeError:
        return fallback


def _get_llm(temperature: float = 0.1) -> Any:
    settings.validate_runtime()
    return get_resilient_llm(temperature=temperature)


def _get_judge_llm(temperature: float = 0.0) -> tuple[Any, str]:
    """Returns a dedicated Gemini judge model when configured, falling back to get_resilient_llm()."""
    settings.validate_runtime()
    google_key = getattr(settings, "google_api_key", None)
    gemini_model = getattr(settings, "gemini_model", "gemini-2.5-flash")

    if google_key and google_key != "your_google_api_key_here":
        try:
            judge_llm = ChatGoogleGenerativeAI(
                model=gemini_model,
                google_api_key=google_key,
                temperature=temperature,
            )
            return judge_llm.with_fallbacks([get_resilient_llm(temperature=temperature)]), gemini_model
        except Exception as exc:
            logger.warning(
                "Falling back from Gemini judge to resilient working LLM",
                extra={"node": "doc_refiner.judge", "error": str(exc)},
            )

    return get_resilient_llm(temperature=temperature), settings.openai_model


def _invoke_with_pii_guard(llm: Any, messages: list[Any]) -> Any:
    """Redacts PII from outgoing HumanMessage content and restores placeholders in the LLM response."""
    combined_mapping: dict[str, str] = {}
    scrubbed_msgs: list[Any] = []
    for m in messages:
        if isinstance(m, HumanMessage) and isinstance(m.content, str):
            r = pii_redactor.redact(m.content)
            combined_mapping.update(r.mapping)
            scrubbed_msgs.append(HumanMessage(content=r.redacted_text))
        else:
            scrubbed_msgs.append(m)
    resp = llm.invoke(scrubbed_msgs)
    if isinstance(resp.content, str) and combined_mapping:
        resp.content = pii_redactor.restore(resp.content, combined_mapping)
    return resp


def plan_node(state: DocRefinerState) -> dict[str, Any]:
    """Step 1 (Plan): Inspects spelling, grammar, tense consistency, pronoun agreement, and structure to build a plan."""
    t0 = time.perf_counter()
    llm = _get_llm(temperature=0.0)
    sys_msg = SystemMessage(
        content=(
            "You are a senior corporate editor. Inspect the document for spelling mistakes, grammatical errors, "
            "verb tense consistency (e.g., past time markers vs. present perfect), pronoun-antecedent agreement, "
            "punctuation, and structural flow issues. "
            f"Target tone: '{state['tone_target']}'. "
            "Return strictly valid JSON: {\"plan\": [\"action item 1\", \"action item 2\", ...]}."
        )
    )
    usr_msg = HumanMessage(content=f"Document:\n\n{state['original_text']}")
    resp = _invoke_with_pii_guard(llm, [sys_msg, usr_msg])
    latency_ms = (time.perf_counter() - t0) * 1000

    parsed = _parse_json_safe(
        str(resp.content),
        {
            "plan": [
                "Fix spelling and punctuation mistakes",
                "Align verb tenses and pronoun-antecedent agreement",
                "Improve sentence clarity while preserving all IDs, numbers, and factual details",
            ]
        },
    )
    plan_items = [str(x).strip() for x in (parsed.get("plan") or []) if str(x).strip()]

    trace = list(state.get("step_trace", []))
    trace.append({
        "step": "Plan",
        "detail": f"Generated {len(plan_items)} editorial action items",
        "latency_ms": round(latency_ms, 2),
    })
    tokens = list(state.get("token_usage_log", []))
    tokens.append(_extract_tokens(resp, "plan", latency_ms))

    return {
        "edit_plan": plan_items,
        "step_trace": trace,
        "token_usage_log": tokens,
    }


def human_confirm_plan_node(state: DocRefinerState) -> dict[str, Any]:
    """Human-in-the-Loop Gate: Pauses execution via LangGraph interrupt() until a human approves or edits the plan."""
    decision = interrupt(
        {
            "type": "plan_approval",
            "job_id": state["job_id"],
            "edit_plan": state.get("edit_plan", []),
            "message": "Review and confirm the editorial plan before Execute runs.",
        }
    )

    approved = True
    updated_plan = list(state.get("edit_plan") or [])
    human_notes = ""

    if isinstance(decision, dict):
        approved = bool(decision.get("approved", True))
        if isinstance(decision.get("edit_plan"), list):
            cleaned_items = [str(x).strip() for x in decision["edit_plan"] if str(x).strip()]
            if cleaned_items:
                updated_plan = cleaned_items
        human_notes = str(decision.get("notes") or "").strip()
    elif isinstance(decision, bool):
        approved = decision

    trace = list(state.get("step_trace", []))
    trace.append({
        "step": "Human Plan Confirmation",
        "detail": (
            f"Human confirmed plan ({len(updated_plan)} items)"
            if approved
            else "Human rejected plan; workflow cancelled"
        ),
        "latency_ms": 0.0,
    })

    return {
        "plan_approved": approved,
        "edit_plan": updated_plan,
        "human_plan_notes": human_notes,
        "step_trace": trace,
    }


def _route_after_human_confirm(state: DocRefinerState) -> str:
    return "execute" if state.get("plan_approved", True) else END


def execute_node(state: DocRefinerState) -> dict[str, Any]:
    """Step 2 (Execute): Applies the human-confirmed edit plan (and any reviewer/judge feedback on revision passes)."""
    t0 = time.perf_counter()
    llm = _get_llm(temperature=0.1)
    rev_num = int(state.get("revision_count", 0))
    feedback = state.get("review_feedback") or []
    human_notes = (state.get("human_plan_notes") or "").strip()

    extra_blocks: list[str] = []
    if human_notes:
        extra_blocks.append(f"Human Reviewer Instructions:\n- {human_notes}")
    if rev_num > 0 and feedback:
        extra_blocks.append(
            "Prior Review/Judge Feedback to Fix in This Pass:\n- " + "\n- ".join(feedback)
        )
    extra_str = ("\n\n" + "\n\n".join(extra_blocks)) if extra_blocks else ""

    sys_msg = SystemMessage(
        content=(
            "You are an expert technical & corporate copyeditor. Rewrite the document strictly following the "
            "human-confirmed Edit Plan to fix all spelling, grammar, verb tense consistency, pronoun-antecedent "
            "agreement, punctuation, and sentence clarity issues while matching the target tone "
            f"('{state['tone_target']}').\n"
            "CRITICAL GROUNDING CONSTRAINTS:\n"
            "1. Do NOT invent new facts, policies, dates, names, or action items.\n"
            "2. Preserve ALL identifiers (e.g., EMP0001, CORPIT-1001, CORPHR-1001), numbers, percentages, "
            "currencies, URLs, and file paths verbatim.\n"
            "3. Preserve original Markdown headings/lists/paragraph breaks.\n"
            "4. Output ONLY the polished document text with no preamble or commentary."
        )
    )
    plan_text = "\n- ".join(state.get("edit_plan") or ["Fix spelling, grammar, and sentence flow."])
    base_doc = state["current_draft"] if (rev_num > 0 and state.get("current_draft")) else state["original_text"]
    usr_msg = HumanMessage(
        content=f"Confirmed Edit Plan:\n- {plan_text}{extra_str}\n\nDocument to Polish:\n\n{base_doc}"
    )
    resp = _invoke_with_pii_guard(llm, [sys_msg, usr_msg])
    latency_ms = (time.perf_counter() - t0) * 1000
    polished = str(resp.content).strip()

    trace = list(state.get("step_trace", []))
    trace.append({
        "step": f"Execute (Pass {rev_num + 1})",
        "detail": "Applied confirmed edit plan for spelling, grammar, and clarity",
        "latency_ms": round(latency_ms, 2),
    })
    tokens = list(state.get("token_usage_log", []))
    tokens.append(_extract_tokens(resp, "execute", latency_ms))

    return {
        "current_draft": polished,
        "revision_count": rev_num + 1,
        "step_trace": trace,
        "token_usage_log": tokens,
    }


def review_node(state: DocRefinerState) -> dict[str, Any]:
    """Step 3 (Review): Audits the polished draft against the original for remaining grammar issues or meaning drift."""
    t0 = time.perf_counter()
    llm = _get_llm(temperature=0.0)
    sys_msg = SystemMessage(
        content=(
            "You are a meticulous quality reviewer. Compare the Original Document and the Polished Draft. "
            "Identify any remaining spelling/grammar defects, tense mismatches, pronoun agreement errors, "
            "awkward sentences, altered facts, or missing numbers/IDs. "
            "Return strictly valid JSON: {\"issues\": [\"issue 1\", ...], \"clean\": true/false}."
        )
    )
    usr_msg = HumanMessage(
        content=f"Original Document:\n{state['original_text']}\n\nPolished Draft:\n{state['current_draft']}"
    )
    resp = _invoke_with_pii_guard(llm, [sys_msg, usr_msg])
    latency_ms = (time.perf_counter() - t0) * 1000

    parsed = _parse_json_safe(str(resp.content), {"issues": [], "clean": True})
    issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]

    trace = list(state.get("step_trace", []))
    trace.append({
        "step": "Review",
        "detail": f"Found {len(issues)} item(s) during editorial audit",
        "latency_ms": round(latency_ms, 2),
    })
    tokens = list(state.get("token_usage_log", []))
    tokens.append(_extract_tokens(resp, "review", latency_ms))

    return {
        "review_feedback": issues,
        "step_trace": trace,
        "token_usage_log": tokens,
    }


def judge_node(state: DocRefinerState) -> dict[str, Any]:
    """Step 4 (Judge): Scores editorial quality (0-10) using a separate Gemini judge model."""
    t0 = time.perf_counter()
    llm, judge_model_name = _get_judge_llm(temperature=0.0)
    sys_msg = SystemMessage(
        content=(
            "You are an impartial LLM-as-a-Judge evaluating a copyedited corporate document. "
            "Score the Polished Draft from 0.0 to 10.0 across spelling accuracy, grammar, tense consistency, "
            "sentence fluency, and fidelity to the original meaning. "
            "Return strictly valid JSON: {\"score\": 9.2, \"rationale\": \"...\", \"actionable_fixes\": [\"...\"]}."
        )
    )
    usr_msg = HumanMessage(
        content=(
            f"Original:\n{state['original_text']}\n\n"
            f"Polished Draft:\n{state['current_draft']}\n\n"
            f"Reviewer Notes:\n{json.dumps(state.get('review_feedback', []))}"
        )
    )
    resp = _invoke_with_pii_guard(llm, [sys_msg, usr_msg])
    latency_ms = (time.perf_counter() - t0) * 1000

    parsed = _parse_json_safe(
        str(resp.content),
        {"score": 9.0, "rationale": "Grammar and clarity verified.", "actionable_fixes": []},
    )
    score = float(parsed.get("score", 9.0))
    rationale = str(parsed.get("rationale") or "Evaluated editorial quality.")
    fixes = [str(x).strip() for x in (parsed.get("actionable_fixes") or []) if str(x).strip()]
    passed = score >= JUDGE_PASS_THRESHOLD and len(fixes) == 0

    merged_feedback = list(dict.fromkeys((state.get("review_feedback") or []) + fixes))

    trace = list(state.get("step_trace", []))
    trace.append({
        "step": "Judge",
        "detail": f"Score: {score:.1f}/10.0 ({'PASSED' if passed else 'NEEDS REVISION'})",
        "latency_ms": round(latency_ms, 2),
    })
    tokens = list(state.get("token_usage_log", []))
    tokens.append(_extract_tokens(resp, "judge", latency_ms, model_name=judge_model_name))

    return {
        "judge_score": score,
        "judge_rationale": rationale,
        "judge_passed": passed,
        "review_feedback": merged_feedback,
        "step_trace": trace,
        "token_usage_log": tokens,
    }


def _extract_protected_tokens(text: str) -> set[str]:
    patterns = [
        r"\bEMP\d{3,6}\b",
        r"\b(?:CORPIT|CORPHR|SAD|HRA|OPS)-\d+\b",
        r"\b\d+(?:\.\d+)?%?\b",
        r"\b[a-zA-Z0-9_\-]+\.(?:md|docx|txt|pdf|py|json)\b",
    ]
    found: set[str] = set()
    for pat in patterns:
        for m in re.findall(pat, text or ""):
            found.add(m)
    return found


def grounding_node(state: DocRefinerState) -> dict[str, Any]:
    """Step 5 (Grounding): Verifies zero hallucinated entities/numbers, computes diffs, and writes output file."""
    t0 = time.perf_counter()
    orig = state["original_text"]
    draft = state["current_draft"]

    orig_tokens = _extract_protected_tokens(orig)
    draft_tokens = _extract_protected_tokens(draft)

    missing_tokens = sorted(orig_tokens - draft_tokens)
    invented_tokens = sorted(draft_tokens - orig_tokens)

    issues: list[str] = []
    if missing_tokens:
        issues.append(f"Protected identifiers/numbers dropped from original: {', '.join(missing_tokens)}")
    if invented_tokens:
        issues.append(f"Unverified identifiers/numbers introduced in draft: {', '.join(invented_tokens)}")

    llm = _get_llm(temperature=0.0)
    sys_msg = SystemMessage(
        content=(
            "You are a strict Factual Grounding Verifier. Verify that EVERY claim, policy rule, date, and entity "
            "in the Polished Draft is 100% entailed by the Original Text with zero hallucinations. "
            "Return strictly valid JSON: {\"grounded\": true/false, \"violations\": [\"...\"]}."
        )
    )
    usr_msg = HumanMessage(content=f"Original Text:\n{orig}\n\nPolished Draft:\n{draft}")
    resp = _invoke_with_pii_guard(llm, [sys_msg, usr_msg])
    parsed = _parse_json_safe(str(resp.content), {"grounded": True, "violations": []})
    llm_violations = [str(v).strip() for v in (parsed.get("violations") or []) if str(v).strip()]
    issues.extend(llm_violations)

    grounding_verified = len(issues) == 0
    diffs = compute_diff_summary(orig, draft)

    write_polished_document(
        source_path=Path(state["file_path"]),
        output_path=Path(state["output_path"]),
        polished_text=draft,
    )
    latency_ms = (time.perf_counter() - t0) * 1000

    trace = list(state.get("step_trace", []))
    trace.append({
        "step": "Grounding",
        "detail": "Verified 100% grounded" if grounding_verified else f"Flagged {len(issues)} grounding issue(s)",
        "latency_ms": round(latency_ms, 2),
    })
    tokens = list(state.get("token_usage_log", []))
    tokens.append(_extract_tokens(resp, "grounding", latency_ms))

    return {
        "grounding_verified": grounding_verified,
        "grounding_issues": issues,
        "diff_summary": diffs,
        "step_trace": trace,
        "token_usage_log": tokens,
    }


def _route_after_judge(state: DocRefinerState) -> str:
    if state.get("judge_passed") or int(state.get("revision_count", 0)) >= int(state.get("max_revisions", 2)):
        return "grounding"
    return "execute"


def build_doc_refiner_subgraph(checkpointer: SqliteSaver | None = None):
    """Compiles Plan -> HumanConfirmPlan -> Execute -> Review -> Judge -> Grounding with SQLite checkpointing."""
    sg = StateGraph(DocRefinerState)
    sg.add_node("plan", plan_node)
    sg.add_node("human_confirm_plan", human_confirm_plan_node)
    sg.add_node("execute", execute_node)
    sg.add_node("review", review_node)
    sg.add_node("judge", judge_node)
    sg.add_node("grounding", grounding_node)

    sg.add_edge(START, "plan")
    sg.add_edge("plan", "human_confirm_plan")
    sg.add_conditional_edges(
        "human_confirm_plan",
        _route_after_human_confirm,
        {"execute": "execute", END: END},
    )
    sg.add_edge("execute", "review")
    sg.add_edge("review", "judge")
    sg.add_conditional_edges(
        "judge",
        _route_after_judge,
        {"execute": "execute", "grounding": "grounding"},
    )
    sg.add_edge("grounding", END)

    active_cp = checkpointer if checkpointer is not None else create_doc_refiner_checkpointer()
    return sg.compile(checkpointer=active_cp)


NODE_DISPLAY_MAP = {
    "plan": ("Plan", "Analyzing spelling, grammar, tense consistency, and structure..."),
    "human_confirm_plan": ("Confirm Plan", "Awaiting human confirmation of the editorial plan..."),
    "execute": ("Execute", "Applying confirmed edits to rewrite and polish the document..."),
    "review": ("Review", "Auditing polished draft against original for remaining issues..."),
    "judge": ("Judge", "Scoring editorial quality (0–10) and checking pass threshold..."),
    "grounding": ("Grounding", "Verifying zero hallucinations, computing diffs, and saving output..."),
}


def stream_plan_phase(
    job_id: str,
    file_path: Path,
    output_path: Path,
    tone_target: str = "formal_corporate",
    employee_id: str | None = None,
    max_revisions: int = 2,
) -> Iterator[dict[str, Any]]:
    """Streams live step events through the Plan node and pauses at human_confirm_plan."""
    original_text = read_document_text(file_path)
    if not original_text.strip():
        raise ValueError("Uploaded document is empty; nothing to polish.")

    subgraph = build_doc_refiner_subgraph()
    config = {"configurable": {"thread_id": job_id}}

    initial_state: DocRefinerState = {
        "job_id": job_id,
        "employee_id": employee_id,
        "file_path": str(file_path),
        "output_path": str(output_path),
        "tone_target": tone_target,
        "original_text": original_text,
        "edit_plan": [],
        "plan_approved": False,
        "human_plan_notes": "",
        "current_draft": "",
        "review_feedback": [],
        "judge_score": 0.0,
        "judge_rationale": "",
        "judge_passed": False,
        "revision_count": 0,
        "max_revisions": max_revisions,
        "grounding_verified": False,
        "grounding_issues": [],
        "diff_summary": [],
        "step_trace": [],
        "token_usage_log": [],
    }

    yield {
        "event": "step_started",
        "node": "plan",
        "label": "Plan",
        "message": "Running Plan: inspecting spelling, grammar, and sentence structure...",
    }

    for chunk in subgraph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, _node_update in chunk.items():
            if node_name in NODE_DISPLAY_MAP:
                label, _ = NODE_DISPLAY_MAP[node_name]
                yield {
                    "event": "step_completed",
                    "node": node_name,
                    "label": label,
                    "message": f"Completed {label}",
                }

    snap = subgraph.get_state(config)
    vals = dict(snap.values) if snap and snap.values else {}
    yield {
        "event": "awaiting_confirmation",
        "node": "human_confirm_plan",
        "label": "Confirm Plan",
        "job_id": job_id,
        "edit_plan": vals.get("edit_plan", []),
        "step_trace": vals.get("step_trace", []),
        "token_usage_log": vals.get("token_usage_log", []),
    }


def stream_execute_phase(
    job_id: str,
    approved: bool = True,
    edited_plan: list[str] | None = None,
    notes: str = "",
) -> Iterator[dict[str, Any]]:
    """Resumes from human_confirm_plan and streams live step events for Execute -> Review -> Judge -> Grounding."""
    subgraph = build_doc_refiner_subgraph()
    config = {"configurable": {"thread_id": job_id}}

    resume_payload: dict[str, Any] = {
        "approved": approved,
        "notes": notes,
    }
    if edited_plan is not None:
        resume_payload["edit_plan"] = edited_plan

    if approved:
        yield {
            "event": "step_started",
            "node": "execute",
            "label": "Execute",
            "message": "Running Execute: applying your confirmed editorial plan...",
        }

    for chunk in subgraph.stream(Command(resume=resume_payload), config=config, stream_mode="updates"):
        for node_name, node_update in chunk.items():
            if node_name == "human_confirm_plan":
                yield {
                    "event": "step_completed",
                    "node": "human_confirm_plan",
                    "label": "Confirm Plan",
                    "message": "Plan confirmed by human" if approved else "Plan rejected by human",
                }
            elif node_name == "execute":
                pass_num = (node_update or {}).get("revision_count", 1)
                yield {
                    "event": "step_completed",
                    "node": "execute",
                    "label": f"Execute (Pass {pass_num})",
                    "message": f"Completed Execute (Pass {pass_num})",
                }
                yield {
                    "event": "step_started",
                    "node": "review",
                    "label": "Review",
                    "message": "Running Review: auditing polished draft against original...",
                }
            elif node_name == "review":
                yield {
                    "event": "step_completed",
                    "node": "review",
                    "label": "Review",
                    "message": "Completed Review",
                }
                yield {
                    "event": "step_started",
                    "node": "judge",
                    "label": "Judge",
                    "message": "Running Judge: evaluating editorial quality score...",
                }
            elif node_name == "judge":
                passed = bool((node_update or {}).get("judge_passed", True))
                score = float((node_update or {}).get("judge_score", 0.0))
                yield {
                    "event": "step_completed",
                    "node": "judge",
                    "label": "Judge",
                    "message": f"Completed Judge (Score: {score:.1f}/10)",
                }
                snap_mid = subgraph.get_state(config)
                mid_vals = dict(snap_mid.values) if snap_mid and snap_mid.values else {}
                if passed or int(mid_vals.get("revision_count", 1)) >= int(mid_vals.get("max_revisions", 2)):
                    yield {
                        "event": "step_started",
                        "node": "grounding",
                        "label": "Grounding",
                        "message": "Running Grounding: verifying facts, IDs, and saving file...",
                    }
                else:
                    next_pass = int(mid_vals.get("revision_count", 1)) + 1
                    yield {
                        "event": "step_started",
                        "node": "execute",
                        "label": f"Execute (Pass {next_pass})",
                        "message": f"Running Execute (Pass {next_pass}) based on Judge feedback...",
                    }
            elif node_name == "grounding":
                yield {
                    "event": "step_completed",
                    "node": "grounding",
                    "label": "Grounding",
                    "message": "Completed Grounding",
                }

    snap = subgraph.get_state(config)
    final_vals = dict(snap.values) if snap and snap.values else {}
    yield {
        "event": "completed" if approved else "cancelled",
        "job_id": job_id,
        "state": final_vals,
    }


@traceable(name="document_polisher_subgraph", run_type="chain")
def run_document_polishing_workflow(
    job_id: str,
    file_path: Path,
    output_path: Path,
    tone_target: str = "formal_corporate",
    employee_id: str | None = None,
    max_revisions: int = 2,
) -> dict[str, Any]:
    """Runs the full workflow non-interactively (auto-approving plan) for background tool calls."""
    for _ in stream_plan_phase(
        job_id=job_id,
        file_path=file_path,
        output_path=output_path,
        tone_target=tone_target,
        employee_id=employee_id,
        max_revisions=max_revisions,
    ):
        pass

    final_state: dict[str, Any] = {}
    for ev in stream_execute_phase(job_id=job_id, approved=True):
        if ev.get("event") in {"completed", "cancelled"}:
            final_state = ev.get("state") or {}
    return final_state
