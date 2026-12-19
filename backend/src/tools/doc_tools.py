"""LangChain tool for running the document polishing workflow."""

import json
from pathlib import Path
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.database.db import complete_document_job, fail_document_job, get_document_job


class DocumentPolishInput(BaseModel):
    job_id: str = Field(..., min_length=4, description="Document job ID returned upon upload (e.g., doc-1a2b3c4d)")
    tone_target: str = Field(default="formal_corporate", description="Desired tone: formal_corporate, kb_runbook, or executive_summary")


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