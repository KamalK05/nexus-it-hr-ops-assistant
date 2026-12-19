"""LangChain tools package for hybrid KB search, employee lookup, tickets, and document polishing."""

from src.config.config import settings
from src.tools.doc_tools import DocumentPolishInput, polish_document_tool
from src.tools.employee_tools import EmployeeLookupInput, employee_lookup_tool
from src.tools.kb_tools import KnowledgeSearchInput, knowledge_search_tool
from src.tools.ticket_tools import (
    TicketCompleteInput,
    TicketCreateInput,
    TicketLookupInput,
    complete_ticket_tool,
    create_ticket_tool,
    ticket_lookup_tool,
)
from src.tools.triage_helpers import (
	_TICKET_VERB_RE,
    HIGH_CRITICAL_KEYWORDS,
    HR_KEYWORDS,
    build_agentic_description,
    has_concrete_symptom_signal,
    infer_priority_from_keywords,
    infer_support_team,
    is_vague_ticket_request,
    polish_issue_summary,
    synthesize_ticket_fields,
)

TOOLS = [
    knowledge_search_tool,
    employee_lookup_tool,
    ticket_lookup_tool,
    create_ticket_tool,
    complete_ticket_tool,
    polish_document_tool,
]

__all__ = [
    "TOOLS",
    "HIGH_CRITICAL_KEYWORDS",
    "HR_KEYWORDS",
    "infer_support_team",
    "infer_priority_from_keywords",
    "has_concrete_symptom_signal",
    "is_vague_ticket_request",
    "polish_issue_summary",
    "synthesize_ticket_fields",
    "build_agentic_description",
    "KnowledgeSearchInput",
    "EmployeeLookupInput",
    "TicketLookupInput",
    "TicketCreateInput",
    "TicketCompleteInput",
    "DocumentPolishInput",
    "knowledge_search_tool",
    "employee_lookup_tool",
    "ticket_lookup_tool",
    "create_ticket_tool",
    "complete_ticket_tool",
    "polish_document_tool",
    "settings",
    "_TICKET_VERB_RE",
]