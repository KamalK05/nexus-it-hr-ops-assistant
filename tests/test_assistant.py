"""Unit & integration smoke tests for NexusOps core triage, hybrid KB search, security guard, and FastAPI."""

import json
from pathlib import Path
import pytest

from src.database.db import create_ticket_record, init_db
from src.knowledge.kb_ingestion import DeterministicHashEmbeddings, hybrid_kb_search
from src.tools import (
    complete_ticket_tool,
    create_ticket_tool,
    infer_priority_from_keywords,
    infer_support_team,
)


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provides a fresh SQLite DB and patches database/tool settings to avoid state leaks."""
    db_file = tmp_path / "test.db"
    init_db(db_file)
    monkeypatch.setattr("src.config.config.settings.db_path", db_file)
    monkeypatch.setattr("src.database.db.settings.db_path", db_file)
    monkeypatch.setattr("src.tools.settings.db_path", db_file)
    monkeypatch.setattr("src.config.jira_client.settings.jira_enabled", False)
    return db_file


def test_ticket_prefixes(isolated_db: Path):
    """Verifies CORPIT- and CORPHR- prefixes are generated per department."""
    it_tk = create_ticket_record("EMP0001", "IT", "VPN & Network", "Medium", "VPN down", "VPN failing", db_path=isolated_db)
    hr_tk = create_ticket_record("EMP0001", "HR", "Leave & Attendance", "Low", "Leave balance", "Need leave update", db_path=isolated_db)

    assert it_tk["ticket_id"].startswith("CORPIT-")
    assert hr_tk["ticket_id"].startswith("CORPHR-")


@pytest.mark.parametrize(
    "text,expected_team",
    [
        ("Need help with leave balance and payroll", "HR"),
        ("Cannot connect to corporate VPN or Okta MFA", "IT"),
    ],
)
def test_infer_support_team(text: str, expected_team: str):
    """Verifies automated IT vs. HR routing from request keywords."""
    assert infer_support_team(text) == expected_team


@pytest.mark.parametrize(
    "text,expected_priority",
    [
        ("Production screen stuck and fatal error", "High"),
        ("Need clarification on annual leave carryover", "Medium"),
    ],
)
def test_infer_priority_from_keywords(text: str, expected_priority: str):
    """Verifies automated priority triage from urgency keywords."""
    assert infer_priority_from_keywords(text) == expected_priority


def test_hybrid_search_returns_local_path(tmp_path: Path):
    """Verifies hybrid_kb_search returns chunks backed by local Markdown paths."""
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "kb_docs"
    chroma_dir = tmp_path / "chroma"
    results = hybrid_kb_search(
        query="VPN connection issue MFA",
        top_k=2,
        docs_dir=docs_dir,
        chroma_path=chroma_dir,
        embedding_fn=DeterministicHashEmbeddings(),
    )
    assert len(results) >= 1
    assert "local_path" in results[0]
    assert not results[0]["local_path"].startswith("http")


def test_complete_ticket_verifies_employee_id(isolated_db: Path, monkeypatch: pytest.MonkeyPatch):
    """Verifies complete_ticket_tool blocks mismatched employees and allows the owner."""
    import src.database.db as db_mod

    orig_lookup = db_mod.lookup_tickets
    orig_mark_done = db_mod.mark_ticket_done
    monkeypatch.setattr(
        "src.tools.mark_ticket_done",
        lambda *args, **kwargs: orig_mark_done(*args, **{**kwargs, "db_path": isolated_db}),
        raising=False,
    )
    orig_complete = db_mod.complete_ticket_record if hasattr(db_mod, "complete_ticket_record") else None

    monkeypatch.setattr(
        "src.tools.lookup_tickets",
        lambda *args, **kwargs: orig_lookup(*args, **{**kwargs, "db_path": isolated_db}),
        raising=False,
    )
    if orig_complete is not None:
        monkeypatch.setattr(
            "src.tools.complete_ticket_record",
            lambda *args, **kwargs: orig_complete(*args, **{**kwargs, "db_path": isolated_db}),
            raising=False,
        )

    tk = create_ticket_record(
        "EMP0001",
        "IT",
        "VPN & Network",
        "High",
        "Production VPN drop",
        "Production VPN drops every few minutes",
        db_path=isolated_db,
    )
    tid = tk["ticket_id"]
    
    mismatch = json.loads(complete_ticket_tool.invoke({"ticket_id": tid, "employee_id": "EMP0002"}))
    assert mismatch["completed"] is False
    assert mismatch["reason"] == "employee_mismatch"
    
    db_mod.assign_ticket_to_employee(
		ticket_id=tid,
		assignee_id="EMP0001",
		reason="Assigned for test completion",
		db_path=isolated_db,
	)
    
    matched = json.loads(complete_ticket_tool.invoke({"ticket_id": tid, "employee_id": "EMP0001"}))
    assert matched["completed"] is True, f"Expected completion to succeed, got: {matched}"
    assert matched["ticket"]["status"] == "Done"


def test_fastapi_endpoints_decoupled(tmp_path: Path, isolated_db: Path, monkeypatch: pytest.MonkeyPatch):
    """Smoke-tests FastAPI /health, /employees, and /chat (with mocked LLM turn) offline."""
    from fastapi.testclient import TestClient
    from api.main import app

    ckpt_file = tmp_path / "api_ckpt.db"
    chroma_dir = tmp_path / "api_chroma"

    monkeypatch.setattr("src.config.config.settings.db_path", isolated_db)
    monkeypatch.setattr("src.config.config.settings.checkpoint_db_path", ckpt_file)
    monkeypatch.setattr("src.graph.settings.checkpoint_db_path", ckpt_file)
    monkeypatch.setattr("src.config.config.settings.chroma_path", chroma_dir)
    monkeypatch.setattr("src.knowledge.kb_ingestion.settings.chroma_path", chroma_dir)
    monkeypatch.setattr("src.config.config.settings.enable_embedded_batch_worker", False)

    # Stub the chat graph turn so tests stay fast, deterministic, and $0 in CI/CD
    monkeypatch.setattr(
        "api.main.run_assistant_turn",
        lambda thread_id, message, **kwargs: {
            "reply": f"Mocked response for {message}",
            "thread_id": thread_id,
            "intent": "employee_lookup",
        },
        raising=False,
    )

    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        employees = client.get("/api/v1/employees")
        assert employees.status_code == 200
        emp_list = employees.json()
        assert len(emp_list) >= 1
        assert {"employee_id", "full_name"}.issubset(emp_list[0].keys())

        # Validation error check (missing required fields)
        bad_chat = client.post("/api/v1/chat", json={})
        assert bad_chat.status_code == 422

        chat_res = client.post(
            "/api/v1/chat",
            json={"thread_id": "test-thread-1", "message": "Give me employee details for EMP0001"},
        )
        assert chat_res.status_code == 200
        assert "reply" in chat_res.json()
