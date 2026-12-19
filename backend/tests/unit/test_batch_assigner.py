"""Unit tests for workload-aware background batch assigner (src/batch/batch_assigner.py)."""

from pathlib import Path
import pytest

from src.batch.batch_assigner import _deterministic_best_agent, run_batch_ticket_assignment
from src.database.db import create_ticket_record, init_db


def test_deterministic_best_agent_picks_lowest_load():
    agents = [
        {"employee_id": "EMP0003", "full_name": "B", "active_ticket_count": 1},
        {"employee_id": "EMP0002", "full_name": "A", "active_ticket_count": 1},
        {"employee_id": "EMP0004", "full_name": "C", "active_ticket_count": 3},
    ]
    best = _deterministic_best_agent(agents)
    # Tie-broken by employee_id
    assert best["employee_id"] == "EMP0002"


def test_run_batch_ticket_assignment_offline_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "batch_test.db"
    init_db(db_file)
    monkeypatch.setattr("src.database.db.settings.db_path", db_file)
    monkeypatch.setattr("src.batch.batch_assigner.is_jira_configured", lambda: False)

    t1 = create_ticket_record(
        employee_id="EMP0001",
        support_team="IT",
        category="VPN & Network",
        priority="High",
        subject="VPN timeout",
        description="VPN drops on macOS",
        db_path=db_file,
    )
    t2 = create_ticket_record(
        employee_id="EMP0001",
        support_team="HR",
        category="Leave & Attendance",
        priority="Medium",
        subject="Leave update",
        description="Need PTO adjustment",
        db_path=db_file,
    )

    report = run_batch_ticket_assignment(db_path=db_file, use_llm=False)
    assert report["status"] == "completed"
    assert report["processed_count"] == 2
    assert len(report["assigned"]) == 2
    assert len(report["skipped"]) == 0

    assigned_ids = {t["ticket_id"] for t in report["assigned"]}
    assert t1["ticket_id"] in assigned_ids
    assert t2["ticket_id"] in assigned_ids
    assert all(t["status"] == "In Progress" for t in report["assigned"])
    assert all(t["assigned_to"] for t in report["assigned"])

    # Second sweep should find zero unassigned Open tickets
    report_2 = run_batch_ticket_assignment(db_path=db_file, use_llm=False)
    assert report_2["processed_count"] == 0
    assert report_2["assigned"] == []
