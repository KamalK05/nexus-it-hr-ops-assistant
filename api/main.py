"""FastAPI backend exposing the LangGraph agent, ticket/employee APIs, KB viewer, streaming HITL document polisher, logs, and batch sweeps."""

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from langchain_core.messages import HumanMessage

from api.schemas import (
    AssignTicketRequest,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SessionStateResponse,
    TokenSummary,
)
from src.batch.batch_assigner import (
    get_last_batch_report,
    run_batch_ticket_assignment,
    start_background_batch_scheduler,
)
from src.config.config import settings
from src.config.jira_client import (
    assign_jira_issue,
    find_jira_user_account_id,
    is_jira_configured,
    transition_jira_issue,
)
from src.database.db import (
    assign_ticket_to_employee,
    complete_document_job,
    create_document_job,
    fail_document_job,
    get_document_job,
    get_employee,
    init_db,
    list_document_jobs,
    list_employees,
    lookup_tickets,
)
from src.graph import build_assistant_graph, create_sqlite_checkpointer
from src.knowledge.kb_ingestion import ingest_knowledge_base
from src.knowledge.kb_viewer import list_kb_markdown_files, read_kb_document
from src.logging.logger import get_logger, read_daily_logs
from src.workflows.doc_io import SUPPORTED_EXTENSIONS
from src.workflows.doc_refiner import (
    run_document_polishing_workflow,
    stream_execute_phase,
    stream_plan_phase,
)

logger = get_logger("it_ops.api", settings.log_dir, settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes SQLite, ChromaDB KB vectors, and compiled LangGraph once on API startup."""
    settings.configure_langsmith()
    init_db()
    ingest_knowledge_base(force_rebuild=False)
    if settings.enable_embedded_batch_worker:
        start_background_batch_scheduler(interval_seconds=settings.batch_interval_seconds)
    checkpointer = create_sqlite_checkpointer(settings.checkpoint_db_path)
    app.state.graph = build_assistant_graph(checkpointer=checkpointer)
    logger.info("FastAPI IT & HR Operations backend initialized", extra={"node": "api_startup"})
    yield


app = FastAPI(
    title="AI IT & HR Operations Assistant API",
    version="2.2.0",
    description="Decoupled REST API for LangGraph agent execution, ticket/employee management, KB docs, HITL document polishing, and batch dispatch.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_graph():
    graph = getattr(app.state, "graph", None)
    if graph is None:
        settings.configure_langsmith()
        init_db()
        checkpointer = create_sqlite_checkpointer(settings.checkpoint_db_path)
        graph = build_assistant_graph(checkpointer=checkpointer)
        app.state.graph = graph
    return graph


@app.get("/health", response_model=HealthResponse, tags=["System"])
@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Returns API health and active integration flags."""
    return HealthResponse(
        status="ok",
        jira_configured=is_jira_configured(),
        jira_enabled=settings.jira_enabled,
        embedded_batch_worker=settings.enable_embedded_batch_worker,
    )


@app.get("/api/v1/sessions/{thread_id}", response_model=SessionStateResponse, tags=["Agent"])
def get_session_state(thread_id: str) -> SessionStateResponse:
    """Hydrates saved conversation messages, tool events, and flow steps from LangGraph checkpoints."""
    graph = _get_graph()
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values if snapshot and snapshot.values else {}

    history: list[dict[str, Any]] = []
    for msg in values.get("messages", []):
        mtype = getattr(msg, "type", None)
        if mtype == "human" and msg.content:
            history.append({"role": "user", "content": msg.content})
        elif mtype == "ai" and msg.content and not getattr(msg, "tool_calls", None):
            history.append({"role": "assistant", "content": msg.content})

    return SessionStateResponse(
        thread_id=thread_id,
        chat_history=history,
        last_tool_events=values.get("tool_events", []),
        token_usage_log=values.get("token_usage_log", []),
        flow_steps=values.get("flow_steps", []),
        last_created_ticket=values.get("last_created_ticket"),
        known_employee_id=values.get("employee_id") or "EMP0001",
    )


@app.post("/api/v1/chat", response_model=ChatResponse, tags=["Agent"])
def chat_turn(payload: ChatRequest) -> ChatResponse:
    """Executes one conversational turn against the compiled LangGraph workflow."""
    graph = _get_graph()
    config = {"configurable": {"thread_id": payload.thread_id}}

    prev_snapshot = graph.get_state(config)
    prev_values = prev_snapshot.values if prev_snapshot and prev_snapshot.values else {}
    prev_ev_count = len(prev_values.get("tool_events", []))
    prev_tok_count = len(prev_values.get("token_usage_log", []))

    graph_input: dict[str, Any] = {"messages": [HumanMessage(content=payload.message)]}
    if payload.employee_id and not prev_values.get("employee_id"):
        graph_input["employee_id"] = payload.employee_id.strip().upper()

    try:
        result = graph.invoke(graph_input, config=config)
    except Exception as exc:
        logger.error("Agent invocation failed", extra={"thread_id": payload.thread_id, "error": str(exc)}, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent execution error: {exc}") from exc

    all_events = result.get("tool_events", [])
    new_events = all_events[prev_ev_count:]

    ai_msgs = [m for m in result.get("messages", []) if getattr(m, "type", None) == "ai" and m.content]
    reply_text = ai_msgs[-1].content if ai_msgs else "Done."

    token_log = result.get("token_usage_log", [])
    turn_tokens = token_log[prev_tok_count:]
    p_sum = sum(x.get("prompt_tokens", 0) for x in turn_tokens)
    c_sum = sum(x.get("completion_tokens", 0) for x in turn_tokens)
    t_sum = sum(x.get("total_tokens", 0) for x in turn_tokens)
    if t_sum == 0:
        p_sum = max(1, len(payload.message.split()))
        c_sum = max(1, len(reply_text.split()))
        t_sum = p_sum + c_sum

    token_summary = TokenSummary(
        prompt_tokens=p_sum,
        completion_tokens=c_sum,
        total_tokens=t_sum,
    )

    tools_used: list[str] = list(
        dict.fromkeys(
            ev["tool_name"]
            for ev in new_events
            if ev.get("tool_name")
        )
    )

    evidence_articles: list[dict[str, Any]] = []
    for ev in new_events:
        if ev.get("tool_name") == "knowledge_search":
            arts = (ev.get("payload") or {}).get("articles") or []
            evidence_articles.extend(arts)

    return ChatResponse(
        thread_id=payload.thread_id,
        reply=reply_text,
        employee_id=result.get("employee_id"),
        last_intent=result.get("last_intent"),
        last_created_ticket=result.get("last_created_ticket"),
        tools_used=tools_used,
        token_usage=token_summary,
        token_info=token_summary,
        evidence=evidence_articles,
        new_tool_events=new_events,
        flow_steps=result.get("flow_steps", []),
    )


@app.get("/api/v1/tickets", tags=["Tickets"])
def get_tickets(
    ticket_id: str | None = Query(default=None),
    employee_id: str | None = Query(default=None),
    assigned_to: str | None = Query(default=None),
    support_team: str | None = Query(default=None),
    project: str | None = Query(default=None),
    status: str | None = Query(default=None),
    unassigned_only: bool = Query(default=False),
) -> list[dict[str, Any]]:
    """Queries IT (CORPIT-*) and HR (CORPHR-*) tickets from SQLite."""
    resolved_team = support_team
    if not resolved_team and project:
        proj_upper = project.strip().upper()
        if proj_upper == "CORPIT":
            resolved_team = "IT"
        elif proj_upper == "CORPHR":
            resolved_team = "HR"

    tickets = lookup_tickets(
        ticket_id=ticket_id,
        employee_id=employee_id,
        assigned_to=assigned_to,
        support_team=resolved_team,
        unassigned_only=unassigned_only,
    )
    if status:
        normalized_status = status.strip().lower()
        tickets = [
            t for t in tickets
            if str(t.get("status", "")).strip().lower() == normalized_status
        ]
    return tickets


@app.patch("/api/v1/tickets/{ticket_id}/assign", tags=["Tickets"])
def assign_ticket(ticket_id: str, payload: AssignTicketRequest) -> dict[str, Any]:
    """Assigns a ticket to a specialist in JIRA (if configured) and transitions SQLite status to In Progress."""
    matches = lookup_tickets(ticket_id=ticket_id)
    if not matches:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_id}' not found.")
    agent = get_employee(payload.assignee_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Employee '{payload.assignee_id}' not found.")

    tk = matches[0]
    jira_key = (tk.get("jira_issue_key") or tk["ticket_id"]).strip().upper()
    if is_jira_configured() and jira_key:
        account_id = (agent.get("jira_account_id") or "").strip()
        if not account_id:
            account_id = (
                find_jira_user_account_id(agent.get("email", ""))
                or find_jira_user_account_id(agent.get("full_name", ""))
                or ""
            )
        assign_res = assign_jira_issue(jira_key, account_id or None)
        if assign_res.get("error"):
            raise HTTPException(status_code=502, detail=f"JIRA assignment failed: {assign_res['error']}")
        trans_res = transition_jira_issue(jira_key, "In Progress")
        if not trans_res.get("updated"):
            raise HTTPException(
                status_code=502,
                detail=f"JIRA transition to 'In Progress' failed: {trans_res.get('error') or trans_res.get('reason')}",
            )

    try:
        reason = payload.reason or f"Assigned via API to {payload.assignee_id}"
        return assign_ticket_to_employee(ticket_id=ticket_id, assignee_id=payload.assignee_id, reason=reason)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/employees", tags=["Employees"])
def get_employees() -> list[dict[str, Any]]:
    """Lists all employees along with active workload counts and working-today status."""
    return list_employees()


@app.get("/api/v1/kb/docs", tags=["Knowledge Base"])
def get_kb_docs() -> list[str]:
    """Lists available Markdown policy and runbook relative paths."""
    base = settings.kb_docs_dir.resolve()
    return [p.resolve().relative_to(base).as_posix() for p in list_kb_markdown_files()]


@app.get("/api/v1/kb/docs/{doc_path:path}", tags=["Knowledge Base"])
def get_kb_doc_content(doc_path: str) -> dict[str, Any]:
    """Reads the Markdown content of a specific knowledge base file."""
    doc = read_kb_document(doc_path)
    if not doc.get("found"):
        raise HTTPException(status_code=404, detail=doc.get("error") or "Document not found")
    return doc


@app.post("/api/v1/documents/plan/stream", tags=["Documents"])
async def stream_document_plan(
    file: UploadFile = File(...),
    tone_target: str = Form(default="formal_corporate"),
    employee_id: str | None = Form(default=None),
):
    """Uploads a document, streams the Plan step via NDJSON, and pauses at human_confirm_plan."""
    orig_name = Path(file.filename or "document.txt").name
    ext = Path(orig_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    job_id = f"doc-{uuid.uuid4().hex[:8]}"
    job_dir = Path("data/uploads") / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"
    output_path = job_dir / f"polished_{orig_name}"

    content_bytes = await file.read()
    input_path.write_bytes(content_bytes)

    job_rec = create_document_job(
        job_id=job_id,
        original_filename=orig_name,
        input_path=str(input_path),
        output_path=str(output_path),
        tone_target=tone_target,
        employee_id=employee_id,
    )

    def _event_gen():
        yield json.dumps({"event": "job_created", "job": job_rec}) + "\n"
        try:
            for ev in stream_plan_phase(
                job_id=job_id,
                file_path=input_path,
                output_path=output_path,
                tone_target=tone_target,
                employee_id=employee_id,
            ):
                yield json.dumps(ev) + "\n"
        except Exception as exc:
            fail_document_job(job_id, str(exc))
            yield json.dumps({"event": "error", "job_id": job_id, "error": str(exc)}) + "\n"

    return StreamingResponse(_event_gen(), media_type="application/x-ndjson")


@app.post("/api/v1/documents/{job_id}/execute/stream", tags=["Documents"])
def stream_document_execute(
    job_id: str,
    payload: dict[str, Any] = Body(default={"approved": True}),
):
    """Resumes a paused document job after human plan confirmation and streams Execute -> Review -> Judge -> Grounding."""
    job = get_document_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Document job '{job_id}' not found.")

    approved = bool(payload.get("approved", True))
    edited_plan = payload.get("edit_plan") if isinstance(payload.get("edit_plan"), list) else None
    notes = str(payload.get("notes") or "")

    def _event_gen():
        try:
            for ev in stream_execute_phase(
                job_id=job_id,
                approved=approved,
                edited_plan=edited_plan,
                notes=notes,
            ):
                if ev.get("event") in {"completed", "cancelled"}:
                    res = ev.get("state") or {}
                    if not approved:
                        fail_document_job(job_id, "Plan rejected by human reviewer.")
                        yield json.dumps({"event": "cancelled", "job_id": job_id}) + "\n"
                        return

                    summary_payload = {
                        "edit_plan": res.get("edit_plan", []),
                        "judge_score": res.get("judge_score", 0.0),
                        "judge_rationale": res.get("judge_rationale", ""),
                        "grounding_verified": res.get("grounding_verified", False),
                        "grounding_issues": res.get("grounding_issues", []),
                        "revision_count": res.get("revision_count", 1),
                        "diff_summary": res.get("diff_summary", []),
                        "step_trace": res.get("step_trace", []),
                        "token_usage_log": res.get("token_usage_log", []),
                        "original_text": res.get("original_text", ""),
                        "polished_text": res.get("current_draft", ""),
                    }
                    updated_job = complete_document_job(
                        job_id=job_id,
                        judge_score=float(res.get("judge_score", 0.0)),
                        grounding_verified=bool(res.get("grounding_verified", False)),
                        revision_count=int(res.get("revision_count", 1)),
                        result_json=json.dumps(summary_payload),
                    )
                    yield json.dumps({
                        "event": "completed",
                        "job": updated_job,
                        "details": summary_payload,
                    }) + "\n"
                else:
                    yield json.dumps(ev) + "\n"
        except Exception as exc:
            fail_document_job(job_id, str(exc))
            yield json.dumps({"event": "error", "job_id": job_id, "error": str(exc)}) + "\n"

    return StreamingResponse(_event_gen(), media_type="application/x-ndjson")


@app.post("/api/v1/documents/polish", tags=["Documents"])
async def polish_uploaded_document(
    file: UploadFile = File(...),
    tone_target: str = Form(default="formal_corporate"),
    employee_id: str | None = Form(default=None),
) -> dict[str, Any]:
    """One-shot endpoint (auto-approves plan) for non-interactive API callers."""
    orig_name = Path(file.filename or "document.txt").name
    ext = Path(orig_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    job_id = f"doc-{uuid.uuid4().hex[:8]}"
    job_dir = Path("data/uploads") / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"
    output_path = job_dir / f"polished_{orig_name}"

    content_bytes = await file.read()
    input_path.write_bytes(content_bytes)

    create_document_job(
        job_id=job_id,
        original_filename=orig_name,
        input_path=str(input_path),
        output_path=str(output_path),
        tone_target=tone_target,
        employee_id=employee_id,
    )

    try:
        res = run_document_polishing_workflow(
            job_id=job_id,
            file_path=input_path,
            output_path=output_path,
            tone_target=tone_target,
            employee_id=employee_id,
        )
        summary_payload = {
            "edit_plan": res.get("edit_plan", []),
            "judge_score": res.get("judge_score", 0.0),
            "judge_rationale": res.get("judge_rationale", ""),
            "grounding_verified": res.get("grounding_verified", False),
            "grounding_issues": res.get("grounding_issues", []),
            "revision_count": res.get("revision_count", 1),
            "diff_summary": res.get("diff_summary", []),
            "step_trace": res.get("step_trace", []),
            "token_usage_log": res.get("token_usage_log", []),
            "original_text": res.get("original_text", ""),
            "polished_text": res.get("current_draft", ""),
        }
        job_rec = complete_document_job(
            job_id=job_id,
            judge_score=float(res.get("judge_score", 0.0)),
            grounding_verified=bool(res.get("grounding_verified", False)),
            revision_count=int(res.get("revision_count", 1)),
            result_json=json.dumps(summary_payload),
        )
        return {"job": job_rec, "details": summary_payload}
    except Exception as exc:
        fail_document_job(job_id, str(exc))
        logger.error("Document polishing failed", extra={"job_id": job_id, "error": str(exc)}, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Document polishing error: {exc}") from exc


@app.get("/api/v1/documents", tags=["Documents"])
def get_recent_document_jobs(limit: int = Query(default=20, ge=1, le=100)) -> list[dict[str, Any]]:
    """Lists recent document polishing jobs."""
    return list_document_jobs(limit=limit)


@app.get("/api/v1/documents/{job_id}", tags=["Documents"])
def get_document_job_details(job_id: str) -> dict[str, Any]:
    """Fetches a document job's status, Judge score, Grounding check, and before/after diffs."""
    job = get_document_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Document job '{job_id}' not found.")
    details = json.loads(job["result_json"]) if job.get("result_json") else {}
    return {"job": job, "details": details}


@app.get("/api/v1/documents/{job_id}/download", tags=["Documents"])
def download_polished_document(job_id: str):
    """Downloads the polished output file (.docx, .md, or .txt)."""
    job = get_document_job(job_id)
    if not job or job.get("status") != "Completed":
        raise HTTPException(status_code=404, detail="Polished document not ready or job not found.")
    out_path = Path(job["output_path"])
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Polished file missing from storage.")
    return FileResponse(
        path=str(out_path),
        filename=out_path.name,
        media_type="application/octet-stream",
    )


@app.get("/api/v1/logs", response_class=PlainTextResponse, tags=["Observability"])
def get_daily_logs(employee_id: str | None = Query(default=None)) -> str:
    """Exports today's structured log entries, optionally filtered by Employee ID."""
    return read_daily_logs(settings.log_dir, employee_id_filter=employee_id or None)


@app.get("/api/v1/batch/status", tags=["Batch Worker"])
def get_batch_status() -> dict[str, Any]:
    """Returns the latest batch assignment telemetry report."""
    return get_last_batch_report()


@app.post("/api/v1/batch/sweep", tags=["Batch Worker"])
def trigger_batch_sweep() -> dict[str, Any]:
    """Triggers an on-demand batch assignment sweep for unassigned Open tickets."""
    return run_batch_ticket_assignment()
