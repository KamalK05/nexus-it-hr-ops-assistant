"""LangChain tool for hybrid semantic + BM25 knowledge base search."""

import json
import time
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config.config import settings
from src.knowledge.kb_ingestion import hybrid_kb_search
from src.logging.logger import get_logger

logger = get_logger("it_ops.tools.kb", settings.log_dir, settings.log_level)


class KnowledgeSearchInput(BaseModel):
    query: str = Field(..., min_length=2, description="Search keywords or question about IT/HR/company policies")
    top_k: int = Field(default=3, ge=1, le=8, description="Number of top policy chunks to retrieve")


@tool("knowledge_search", args_schema=KnowledgeSearchInput)
def knowledge_search_tool(query: str, top_k: int = 3) -> str:
    """Executes hybrid semantic + keyword retrieval over company policy and troubleshooting documents."""
    t0 = time.perf_counter()
    logger.info(
        "Tool call started: knowledge_search",
        extra={"tool": "knowledge_search", "tool_args": {"query": query, "top_k": top_k}},
    )
    try:
        results = hybrid_kb_search(query=query, top_k=top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Tool call completed: knowledge_search",
            extra={
                "tool": "knowledge_search",
                "tool_status": "success" if results else "empty",
                "latency_ms": latency_ms,
            },
        )
        return json.dumps({
            "found": len(results) > 0,
            "retrieval_mode": "hybrid_cosine_bm25",
            "articles": results,
        })
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.error(
            "Tool call failed: knowledge_search",
            extra={"tool": "knowledge_search", "tool_status": "error", "latency_ms": latency_ms, "error": str(exc)},
            exc_info=True,
        )
        return json.dumps({"found": False, "error": f"Knowledge base search failed: {exc}"})