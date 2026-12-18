"""SQLite persistence layer for employees, CORPIT-/CORPHR- support tickets, and document polishing jobs."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config.config import settings
from src.config.jira_client import build_jira_browse_url
from src.logging.logger import get_logger

logger = get_logger("it_ops.db", settings.log_dir, settings.log_level)

TEAM_PREFIX_MAP = {
    "IT": "CORPIT",
    "HR": "CORPHR",
}

SEED_EMPLOYEES = [
    (
        "EMP0001",
        "Kamal Kant",
        "kamalkantshrivastava@gmail.com",
        "+91-9876543210",
        "Flat 402, Prestige Tech Vista, Bellandur, Bengaluru, Karnataka 560103",
        "Engineering",
        "Senior Software Engineer",
        "Bengaluru",
        0,
        1,
        None,
    ),
    (
        "EMP0002",
        "Garima Gulati",
        "garimagulati018@gmail.com",
        "+91-9876543211",
        "Villa 18, Palm Meadows, Whitefield, Bengaluru, Karnataka 560066",
        "HR",
        "HR Operations Specialist",
        "Bengaluru",
        1,
        1,
        None,
    ),
    (
        "EMP0003",
        "Piyush Shrivastava",
        "piyushshri212@gmail.com",
        "+91-9876543212",
        "B-704, Brigade Metropolis, Mahadevapura, Bengaluru, Karnataka 560048",
        "IT",
        "IT Systems Engineer",
        "Bengaluru",
        1,
        1,
        None,
    ),
]


def get_jira_ticket_url(ticket_id: str, jira_issue_key: str | None = None) -> str:
    """Builds a JIRA Cloud browse URL for a ticket when JIRA integration is active."""
    effective_key = (jira_issue_key or ticket_id or "").strip().upper()
    return build_jira_browse_url(effective_key)


@contextmanager
def get_connection(db_path: Path = settings.db_path):
    """Provides a transactional SQLite connection context manager with automatic commit/rollback."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception as exc:
        conn.rollback()
        logger.error(
            "SQLite transaction rolled back",
            extra={"error": str(exc), "error_type": type(exc).__name__},
            exc_info=True,
        )
        raise
    finally:
        conn.close()


def _ensure_schema_columns(conn: sqlite3.Connection) -> None:
    """Applies non-destructive column additions if upgrading an existing SQLite DB."""
    emp_cols = {row["name"] for row in conn.execute("PRAGMA table_info(employees)").fetchall()}
    if "phone_number" not in emp_cols:
        conn.execute("ALTER TABLE employees ADD COLUMN phone_number TEXT NOT NULL DEFAULT ''")
    if "address" not in emp_cols:
        conn.execute("ALTER TABLE employees ADD COLUMN address TEXT NOT NULL DEFAULT ''")
    if "jira_account_id" not in emp_cols:
        conn.execute("ALTER TABLE employees ADD COLUMN jira_account_id TEXT")

    ticket_cols = {row["name"] for row in conn.execute("PRAGMA table_info(tickets)").fetchall()}
    if "jira_issue_key" not in ticket_cols:
        conn.execute("ALTER TABLE tickets ADD COLUMN jira_issue_key TEXT")

    for emp_id, _name, _email, phone, addr, *_rest in SEED_EMPLOYEES:
        conn.execute(
            """
            UPDATE employees
            SET phone_number = CASE WHEN COALESCE(phone_number, '') = '' THEN ? ELSE phone_number END,
                address = CASE WHEN COALESCE(address, '') = '' THEN ? ELSE address END
            WHERE employee_id = ?
            """,
            (phone, addr, emp_id),
        )


def init_db(db_path: Path = settings.db_path) -> None:
    """Creates the employees, tickets, and document_jobs SQLite tables and seeds the 3 employee records."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS employees (
                employee_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL,
                phone_number TEXT NOT NULL DEFAULT '',
                address TEXT NOT NULL DEFAULT '',
                department TEXT NOT NULL,
                role_title TEXT NOT NULL,
                location TEXT NOT NULL,
                is_support_agent INTEGER NOT NULL DEFAULT 0,
                is_working_today INTEGER NOT NULL DEFAULT 1,
                jira_account_id TEXT
            );

            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                employee_id TEXT NOT NULL,
                support_team TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                subject TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT NOT NULL,
                assigned_to TEXT,
                assignment_reason TEXT,
                created_at TEXT NOT NULL,
                jira_issue_key TEXT,
                FOREIGN KEY (employee_id) REFERENCES employees(employee_id),
                FOREIGN KEY (assigned_to) REFERENCES employees(employee_id)
            );

            CREATE TABLE IF NOT EXISTS document_jobs (
                job_id TEXT PRIMARY KEY,
                employee_id TEXT,
                original_filename TEXT NOT NULL,
                input_path TEXT NOT NULL,
                output_path TEXT NOT NULL,
                tone_target TEXT NOT NULL DEFAULT 'formal_corporate',
                status TEXT NOT NULL,
                judge_score REAL,
                grounding_verified INTEGER NOT NULL DEFAULT 0,
                revision_count INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_tickets_employee_id ON tickets(employee_id);
            CREATE INDEX IF NOT EXISTS idx_tickets_assigned_to ON tickets(assigned_to);
            CREATE INDEX IF NOT EXISTS idx_tickets_team_status ON tickets(support_team, status);
            CREATE INDEX IF NOT EXISTS idx_doc_jobs_created ON document_jobs(created_at DESC);
            """
        )
        _ensure_schema_columns(conn)
        conn.executemany(
            """
            INSERT OR IGNORE INTO employees (
                employee_id, full_name, email, phone_number, address,
                department, role_title, location,
                is_support_agent, is_working_today, jira_account_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_EMPLOYEES,
        )


def get_employee(employee_id: str, db_path: Path = settings.db_path) -> dict[str, Any] | None:
    """Retrieves full employee directory details from SQLite by employee_id."""
    if not employee_id:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT employee_id, full_name, email, phone_number, address,
                   department, role_title, location,
                   is_support_agent, is_working_today, jira_account_id
            FROM employees WHERE UPPER(employee_id) = ?
            """,
            (employee_id.strip().upper(),),
        ).fetchone()
        return dict(row) if row else None


def list_employees(db_path: Path = settings.db_path) -> list[dict[str, Any]]:
    """Lists all employees in the directory along with their active ticket counts."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT e.employee_id, e.full_name, e.email, e.phone_number, e.address,
                   e.department, e.role_title, e.location,
                   e.is_support_agent, e.is_working_today, e.jira_account_id,
                   COUNT(t.ticket_id) AS active_ticket_count
            FROM employees e
            LEFT JOIN tickets t
              ON e.employee_id = t.assigned_to AND t.status IN ('Open', 'In Progress')
            GROUP BY e.employee_id
            ORDER BY e.employee_id
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_support_agents_with_workload(support_team: str, db_path: Path = settings.db_path) -> list[dict[str, Any]]:
    """Fetches eligible support specialists for a department ordered by lowest active workload."""
    team = support_team.strip().upper()
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT e.employee_id, e.full_name, e.email, e.phone_number, e.address,
                   e.department, e.role_title, e.location,
                   e.is_support_agent, e.is_working_today, e.jira_account_id,
                   COUNT(t.ticket_id) AS active_ticket_count
            FROM employees e
            LEFT JOIN tickets t
              ON e.employee_id = t.assigned_to AND t.status IN ('Open', 'In Progress')
            WHERE UPPER(e.department) = ? AND e.is_support_agent = 1
            GROUP BY e.employee_id
            ORDER BY active_ticket_count ASC, e.employee_id ASC
            """,
            (team,),
        ).fetchall()
        return [dict(r) for r in rows]


def lookup_tickets(
    employee_id: str | None = None,
    assigned_to: str | None = None,
    ticket_id: str | None = None,
    support_team: str | None = None,
    status: str | None = None,
    unassigned_only: bool = False,
    db_path: Path = settings.db_path,
) -> list[dict[str, Any]]:
    """Queries support tickets from SQLite filtered by ticket ID, assignee, requester, or team."""
    clauses = []
    params: list[Any] = []
    if ticket_id:
        clean_tid = ticket_id.strip().upper()
        clauses.append("(UPPER(t.ticket_id) = ? OR UPPER(COALESCE(t.jira_issue_key, '')) = ?)")
        params.extend([clean_tid, clean_tid])
    elif assigned_to:
        clauses.append("UPPER(COALESCE(t.assigned_to, '')) = ?")
        params.append(assigned_to.strip().upper())
    elif employee_id:
        clauses.append("UPPER(t.employee_id) = ?")
        params.append(employee_id.strip().upper())

    if support_team:
        clauses.append("UPPER(t.support_team) = ?")
        params.append(support_team.strip().upper())
    if status and status.strip().lower() != "all":
        clauses.append("UPPER(t.status) = ?")
        params.append(status.strip().upper())
    if unassigned_only:
        clauses.append("t.assigned_to IS NULL AND UPPER(t.status) = 'OPEN'")

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"""
        SELECT t.ticket_id, t.employee_id, t.support_team, t.category, t.priority, t.subject,
               t.description, t.status, t.assigned_to, a.full_name AS assignee_name,
               t.assignment_reason, t.created_at, t.jira_issue_key
        FROM tickets t
        LEFT JOIN employees a ON t.assigned_to = a.employee_id
        {where_sql}
        ORDER BY t.created_at DESC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["jira_url"] = get_jira_ticket_url(item["ticket_id"], item.get("jira_issue_key"))
            results.append(item)
        return results


def find_duplicate_ticket(
    employee_id: str,
    support_team: str,
    category: str,
    subject: str,
    db_path: Path = settings.db_path,
) -> dict[str, Any] | None:
    """Checks whether an active ticket with a similar subject already exists for the employee."""
    normalized_subject = subject.strip().lower()
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT ticket_id, employee_id, support_team, category, priority, subject,
                   status, assigned_to, created_at, jira_issue_key
            FROM tickets
            WHERE UPPER(employee_id) = ?
              AND UPPER(support_team) = UPPER(?)
              AND LOWER(category) = LOWER(?)
              AND status IN ('Open', 'In Progress')
            """,
            (employee_id.strip().upper(), support_team.strip(), category.strip()),
        ).fetchall()
        for r in rows:
            existing_subj = r["subject"].lower()
            if normalized_subject in existing_subj or existing_subj in normalized_subject:
                item = dict(r)
                item["jira_url"] = get_jira_ticket_url(item["ticket_id"], item.get("jira_issue_key"))
                return item
    return None


def _next_ticket_id(conn: sqlite3.Connection, support_team: str) -> str:
    """Generates the next sequential CORPIT-XXXX or CORPHR-XXXX ID."""
    team = support_team.strip().upper()
    prefix = TEAM_PREFIX_MAP.get(team)
    if not prefix:
        raise ValueError(f"Unsupported support_team '{support_team}'. Must be 'IT' or 'HR'.")

    rows = conn.execute(
        "SELECT ticket_id FROM tickets WHERE ticket_id LIKE ?",
        (f"{prefix}-%",),
    ).fetchall()
    max_num = 0
    for r in rows:
        try:
            num = int(r["ticket_id"].split("-")[1])
            if num > max_num:
                max_num = num
        except (IndexError, ValueError):
            continue
    return f"{prefix}-{max_num + 1}"


def create_ticket_record(
    employee_id: str,
    support_team: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
    jira_issue_key: str | None = None,
    db_path: Path = settings.db_path,
) -> dict[str, Any]:
    """Inserts a new support ticket into SQLite with CORPIT- or CORPHR- numbering."""
    emp_id = employee_id.strip().upper()
    team = support_team.strip().upper()
    if team not in TEAM_PREFIX_MAP:
        raise ValueError(f"Invalid support_team '{support_team}'. Expected 'IT' or 'HR'.")

    with get_connection(db_path) as conn:
        emp = conn.execute("SELECT employee_id FROM employees WHERE employee_id = ?", (emp_id,)).fetchone()
        if not emp:
            raise ValueError(f"Employee '{emp_id}' does not exist in the employee directory.")

        generated_id = _next_ticket_id(conn, team)
        final_jira_key = (jira_issue_key or generated_id).strip().upper()
        ticket_id = final_jira_key if jira_issue_key else generated_id
        created_at = datetime.now(timezone.utc).isoformat()
        jira_url = get_jira_ticket_url(ticket_id, final_jira_key)

        record = {
            "ticket_id": ticket_id,
            "employee_id": emp_id,
            "support_team": team,
            "category": category.strip(),
            "priority": priority.strip().title(),
            "subject": subject.strip(),
            "description": description.strip(),
            "status": "Open",
            "assigned_to": None,
            "assignment_reason": "Pending scheduled batch assignment",
            "created_at": created_at,
            "jira_issue_key": final_jira_key,
            "jira_url": jira_url,
        }
        conn.execute(
            """
            INSERT INTO tickets (
                ticket_id, employee_id, support_team, category, priority, subject,
                description, status, assigned_to, assignment_reason, created_at, jira_issue_key
            ) VALUES (
                :ticket_id, :employee_id, :support_team, :category, :priority, :subject,
                :description, :status, :assigned_to, :assignment_reason, :created_at, :jira_issue_key
            )
            """,
            record,
        )
        return record


def sync_ticket_with_jira_key(
    ticket_id: str,
    jira_issue_key: str,
    db_path: Path = settings.db_path,
) -> dict[str, Any] | None:
    """Updates a SQLite ticket record so its ticket_id and jira_issue_key match the JIRA key."""
    clean_old = ticket_id.strip().upper()
    clean_jira = jira_issue_key.strip().upper()
    if not clean_jira:
        return None
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE tickets SET ticket_id = ?, jira_issue_key = ? WHERE UPPER(ticket_id) = ?",
            (clean_jira, clean_jira, clean_old),
        )
    rows = lookup_tickets(ticket_id=clean_jira, db_path=db_path)
    return rows[0] if rows else None


def assign_ticket_to_employee(
    ticket_id: str,
    assignee_id: str,
    reason: str,
    db_path: Path = settings.db_path,
) -> dict[str, Any]:
    """Assigns a support ticket to a specialist in SQLite and transitions its status to In Progress."""
    clean_tid = ticket_id.strip().upper()
    clean_assignee = assignee_id.strip().upper()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT ticket_id FROM tickets WHERE UPPER(ticket_id) = ? OR UPPER(COALESCE(jira_issue_key, '')) = ?",
            (clean_tid, clean_tid),
        ).fetchone()
        if not row:
            raise ValueError(f"Ticket '{clean_tid}' not found.")

        conn.execute(
            """
            UPDATE tickets
            SET assigned_to = ?, assignment_reason = ?, status = 'In Progress'
            WHERE UPPER(ticket_id) = ? OR UPPER(COALESCE(jira_issue_key, '')) = ?
            """,
            (clean_assignee, reason.strip(), clean_tid, clean_tid),
        )
    updated = lookup_tickets(ticket_id=clean_tid, db_path=db_path)
    return updated[0] if updated else {}


def mark_ticket_done(
    ticket_id: str,
    reason: str = "Confirmed completed by user",
    db_path: Path = settings.db_path,
) -> dict[str, Any]:
    """Marks an In Progress ticket as Done in SQLite."""
    clean_tid = ticket_id.strip().upper()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT ticket_id, status FROM tickets WHERE UPPER(ticket_id) = ? OR UPPER(COALESCE(jira_issue_key, '')) = ?",
            (clean_tid, clean_tid),
        ).fetchone()
        if not row:
            raise ValueError(f"Ticket '{clean_tid}' not found.")

        current_status = str(row["status"] or "").strip()
        if current_status.lower() != "in progress":
            raise ValueError(
                f"Ticket '{clean_tid}' is currently '{current_status}'. "
                "A ticket must be in 'In Progress' status before it can be marked as 'Done'."
            )

        conn.execute(
            """
            UPDATE tickets
            SET status = 'Done', assignment_reason = ?
            WHERE UPPER(ticket_id) = ? OR UPPER(COALESCE(jira_issue_key, '')) = ?
            """,
            (reason.strip(), clean_tid, clean_tid),
        )
    updated = lookup_tickets(ticket_id=clean_tid, db_path=db_path)
    return updated[0] if updated else {}


def create_document_job(
    job_id: str,
    original_filename: str,
    input_path: str,
    output_path: str,
    tone_target: str = "formal_corporate",
    employee_id: str | None = None,
    db_path: Path = settings.db_path,
) -> dict[str, Any]:
    """Inserts a new document polishing job in SQLite."""
    created_at = datetime.now(timezone.utc).isoformat()
    clean_emp = employee_id.strip().upper() if employee_id else None
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO document_jobs (
                job_id, employee_id, original_filename, input_path, output_path,
                tone_target, status, judge_score, grounding_verified, revision_count,
                result_json, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Running', NULL, 0, 0, NULL, NULL, ?)
            """,
            (job_id, clean_emp, original_filename, input_path, output_path, tone_target, created_at),
        )
    return get_document_job(job_id, db_path=db_path) or {}


def complete_document_job(
    job_id: str,
    judge_score: float,
    grounding_verified: bool,
    revision_count: int,
    result_json: str,
    db_path: Path = settings.db_path,
) -> dict[str, Any]:
    """Marks a document polishing job as Completed with evaluation metrics."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE document_jobs
            SET status = 'Completed',
                judge_score = ?,
                grounding_verified = ?,
                revision_count = ?,
                result_json = ?,
                error_message = NULL
            WHERE job_id = ?
            """,
            (judge_score, 1 if grounding_verified else 0, revision_count, result_json, job_id),
        )
    return get_document_job(job_id, db_path=db_path) or {}


def fail_document_job(
    job_id: str,
    error_message: str,
    db_path: Path = settings.db_path,
) -> dict[str, Any]:
    """Marks a document polishing job as Failed."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE document_jobs SET status = 'Failed', error_message = ? WHERE job_id = ?",
            (error_message, job_id),
        )
    return get_document_job(job_id, db_path=db_path) or {}


def get_document_job(job_id: str, db_path: Path = settings.db_path) -> dict[str, Any] | None:
    """Fetches a document polishing job by job_id."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM document_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None


def list_document_jobs(limit: int = 20, db_path: Path = settings.db_path) -> list[dict[str, Any]]:
    """Lists recent document polishing jobs."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM document_jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
