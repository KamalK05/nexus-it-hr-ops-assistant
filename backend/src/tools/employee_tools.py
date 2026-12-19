"""LangChain tool for employee directory lookup."""

import json
import time
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config.config import settings
from src.database.db import get_employee
from src.logging.logger import get_logger

logger = get_logger("it_ops.tools.employee", settings.log_dir, settings.log_level)


class EmployeeLookupInput(BaseModel):
    employee_id: str = Field(..., min_length=3, description="Employee ID such as EMP0001, EMP0002, or EMP0003")


@tool("employee_lookup", args_schema=EmployeeLookupInput)
def employee_lookup_tool(employee_id: str) -> str:
    """Fetches structured employee directory details (name, email, phone, address, department, role) from SQLite DB."""
    t0 = time.perf_counter()
    clean_emp = (employee_id or "").strip().upper()
    logger.info(
        "Tool call started: employee_lookup",
        extra={"employee_id": clean_emp, "tool": "employee_lookup", "tool_args": {"employee_id": clean_emp}},
    )
    try:
        emp = get_employee(clean_emp)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Tool call completed: employee_lookup",
            extra={
                "employee_id": clean_emp,
                "tool": "employee_lookup",
                "tool_status": "success" if emp else "not_found",
                "latency_ms": latency_ms,
            },
        )
        if not emp:
            return json.dumps({
                "found": False,
                "source": "sqlite_db",
                "message": f"Employee ID '{clean_emp}' was not found in the employee database.",
            })
        return json.dumps({
            "found": True,
            "source": "sqlite_db",
            "employee": emp,
        })
    except Exception as exc:
        logger.error(
            "Tool call failed: employee_lookup",
            extra={"employee_id": clean_emp, "tool": "employee_lookup", "error": str(exc)},
            exc_info=True,
        )
        return json.dumps({"found": False, "source": "sqlite_db", "error": f"Employee lookup failed: {exc}"})