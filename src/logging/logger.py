"""Structured JSON logging with daily log files and employee_id debugging support."""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STRUCTURED_FIELDS = (
    "employee_id",
    "thread_id",
    "node",
    "tool",
    "tool_args",
    "tool_status",
    "assignee_id",
    "ticket_id",
    "jira_issue_key",
    "support_team",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "model",
    "latency_ms",
    "batch_run_id",
    "interval_seconds",
    "error",
    "error_type",
)


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with ``employee_id`` prominently included."""

    def format(self, record: logging.LogRecord) -> str:
        """Single-Line JSON Log Formatter.

        Role: Single-Line JSON Log Formatter
        Workflow:
            - Serializes every log event as structured JSON with UTC timestamp, `employee_id`, `thread_id`, `node`, `tool`, `ticket_id`, token metrics, and latency.
        """
        emp_id = getattr(record, "employee_id", None) or "UNSPECIFIED"
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "employee_id": emp_id,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in STRUCTURED_FIELDS:
            if key == "employee_id":
                continue
            if hasattr(record, key):
                val = getattr(record, key)
                if val is not None:
                    payload[key] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_daily_log_file(log_dir: Path, date_str: str | None = None) -> Path:
    """Returns the daily log path ``<log_dir>/it_ops_assistant_YYYY-MM-DD.log``.

    Role: Daily Log File Path Resolver
    Workflow:
        - Computes `logs/it_ops_assistant_YYYY-MM-DD.log` in UTC so logs rotate cleanly by calendar day.
    """
    day = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"it_ops_assistant_{day}.log"


def get_logger(name: str, log_dir: Path, level: str = "INFO") -> logging.Logger:
    """Creates or retrieves a structured logger writing to stdout and today's daily log file.

    Role: Midnight-Rollover-Aware Logger Factory
    Workflow:
        - Attaches stdout and daily file handlers with `JsonFormatter`, automatically rotating file handlers if the UTC date changes while the server is running.
    """
    logger = logging.getLogger(name)
    daily_file = get_daily_log_file(log_dir)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = JsonFormatter()

    has_stream = any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers)
    if not has_stream:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    # Ensure daily file handler points to today's date file (handles midnight rollover)
    target_resolved = str(daily_file.resolve())
    matching_file_handlers = [
        h for h in logger.handlers
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "") == target_resolved
    ]
    if not matching_file_handlers:
        # Remove stale day file handlers if date rolled over
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                logger.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        file_handler = logging.FileHandler(daily_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def read_daily_logs(
    log_dir: Path,
    date_str: str | None = None,
    employee_id_filter: str | None = None,
) -> str:
    """Reads daily log lines optionally filtered by ``employee_id``.

    Role: Employee-Filtered Daily Log Reader
    Workflow:
        - Reads today's JSON log file and optionally filters lines by `employee_id` for one-click audit export from the Streamlit sidebar.
    """
    path = get_daily_log_file(log_dir, date_str=date_str)
    if not path.exists():
        return f"No log file found for {path.name}."
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if employee_id_filter and employee_id_filter.strip():
        needle = employee_id_filter.strip().upper()
        matched = [ln for ln in lines if needle in ln.upper()]
        return "\n".join(matched) if matched else f"No log entries matching employee_id={needle} in {path.name}."
    return "\n".join(lines)
