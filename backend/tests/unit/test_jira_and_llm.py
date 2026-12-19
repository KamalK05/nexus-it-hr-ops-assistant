"""Unit tests for Jira client offline handling and LLM fallback factory."""

import pytest

from src.config.jira_client import build_jira_browse_url, create_jira_issue, resolve_project_key
from src.model.llm_factory import call_with_breaker, get_resilient_llm


def test_jira_disabled_gracefully_skips(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.config.jira_client.settings.jira_enabled", False)
    assert build_jira_browse_url("CORPIT-101") == ""

    res = create_jira_issue(
        summary="VPN down",
        description="Cannot connect to VPN",
        support_team="IT",
        ticket_id="CORPIT-101",
    )
    assert res["enabled"] is False
    assert res["created"] is False


def test_resolve_project_key_by_team(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.config.jira_client.settings.jira_it_project_key", "CORPIT")
    monkeypatch.setattr("src.config.jira_client.settings.jira_hr_project_key", "CORPHR")
    assert resolve_project_key("IT") == "CORPIT"
    assert resolve_project_key("HR") == "CORPHR"


def test_llm_factory_raises_when_no_provider_configured(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("ENABLE_OLLAMA_FALLBACK", "false")
    with pytest.raises(RuntimeError, match="No LLM providers could be initialized"):
        get_resilient_llm()


def test_call_with_breaker_none_executes_directly():
    assert call_with_breaker(None, lambda a, b: a + b, 2, 3) == 5
