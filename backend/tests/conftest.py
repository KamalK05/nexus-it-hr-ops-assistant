"""Shared offline pytest fixtures for unit and integration tests."""
import os
import pytest


@pytest.fixture(autouse=True)
def force_offline_defaults(monkeypatch):
    """Ensure Jira Cloud and tracing stay disabled unless explicitly overridden."""
    monkeypatch.setenv("JIRA_ENABLED", os.getenv("JIRA_ENABLED", "false"))
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")