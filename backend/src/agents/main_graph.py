"""LangGraph state machine wiring and SQLite checkpointer factory."""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agents.nodes import (
    agent_decision_node,
    context_and_intent_node,
    record_tool_events_node,
)
from src.config.config import settings
from src.model.state import AssistantState
from src.tools import TOOLS


def create_sqlite_checkpointer(checkpoint_db_path: Path = settings.checkpoint_db_path) -> SqliteSaver:
    """Initializes and returns a SQLite checkpointer for LangGraph state persistence."""
    checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(checkpoint_db_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def build_assistant_graph(checkpointer: BaseCheckpointSaver | None = None):
    builder = StateGraph(AssistantState)
    tool_node = ToolNode(TOOLS, handle_tool_errors=True)

    builder.add_node("context_and_intent", context_and_intent_node)
    builder.add_node("agent", agent_decision_node)
    builder.add_node("tools", tool_node)
    builder.add_node("record_tool_events", record_tool_events_node)

    builder.add_edge(START, "context_and_intent")
    builder.add_edge("context_and_intent", "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "record_tool_events")
    builder.add_edge("record_tool_events", "agent")

    active_checkpointer = checkpointer if checkpointer is not None else create_sqlite_checkpointer()
    return builder.compile(checkpointer=active_checkpointer)