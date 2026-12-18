"""Unit tests for Document Polisher I/O, grounding checks, and Gemini Judge routing."""

from pathlib import Path
from unittest.mock import MagicMock
from src.config.config import settings
from types import SimpleNamespace
import pytest

from src.workflows.doc_io import compute_diff_summary, read_document_text, write_polished_document
from src.workflows.doc_refiner import (
    _extract_protected_tokens,
    _get_judge_llm,
    _parse_json_safe,
    _route_after_human_confirm,
    _route_after_judge,
)


def test_read_write_markdown_and_diff(tmp_path: Path):
    src = tmp_path / "draft.md"
    out = tmp_path / "polished.md"
    original = "# Incident Report\n\nVPN failed for EMP0001 on ticket CORPIT-1001."
    polished = "# Incident Report\n\nThe VPN failed for EMP0001 on ticket CORPIT-1001."

    src.write_text(original, encoding="utf-8")
    assert read_document_text(src) == original

    write_polished_document(src, out, polished)
    assert out.read_text(encoding="utf-8") == polished

    diffs = compute_diff_summary(original, polished)
    assert len(diffs) == 1
    assert diffs[0]["type"] == "replace"


def test_read_document_rejects_unsupported_extension(tmp_path: Path):
    bad = tmp_path / "notes.pdf"
    bad.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        read_document_text(bad)


def test_extract_protected_tokens_catches_ids_numbers_and_files():
    text = "Employee EMP0001 raised CORPIT-1042 and CORPHR-2001 with 99.5% SLA in vpn_network_troubleshooting.md."
    tokens = _extract_protected_tokens(text)
    assert "EMP0001" in tokens
    assert "CORPIT-1042" in tokens
    assert "CORPHR-2001" in tokens
    assert "99.5" in tokens
    assert "vpn_network_troubleshooting.md" in tokens


def test_parse_json_safe_handles_markdown_fences_and_invalid_json():
    fenced = '```json\n{"score": 9.4, "actionable_fixes": []}\n```'
    parsed = _parse_json_safe(fenced, {"score": 0.0})
    assert parsed["score"] == 9.4

    fallback = {"score": 9.0, "rationale": "fallback"}
    assert _parse_json_safe("not valid json", fallback) == fallback


def test_route_after_judge_and_human_confirm():
    assert _route_after_human_confirm({"plan_approved": True}) == "execute"
    assert _route_after_human_confirm({"plan_approved": False}) == "__end__"

    assert _route_after_judge({"judge_passed": True, "revision_count": 1, "max_revisions": 2}) == "grounding"
    assert _route_after_judge({"judge_passed": False, "revision_count": 2, "max_revisions": 2}) == "grounding"
    assert _route_after_judge({"judge_passed": False, "revision_count": 1, "max_revisions": 2}) == "execute"


def test_get_judge_llm_uses_gemini_when_configured(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(type(settings), "validate_runtime", lambda self: None)
    monkeypatch.setattr("src.workflows.doc_refiner.settings.google_api_key", "AIza-fake-test-key", raising=False)
    monkeypatch.setattr("src.workflows.doc_refiner.settings.gemini_model", "gemini-2.5-flash", raising=False)
    monkeypatch.setattr("src.workflows.doc_refiner.get_resilient_llm", lambda temperature=0.0: MagicMock())

    mock_gemini = MagicMock()
    mock_gemini.with_fallbacks.return_value = "wrapped_gemini_judge"
    monkeypatch.setattr("src.workflows.doc_refiner.ChatGoogleGenerativeAI", lambda **kwargs: mock_gemini)

    llm, model_name = _get_judge_llm(temperature=0.0)
    assert llm == "wrapped_gemini_judge"
    assert model_name == "gemini-2.5-flash"
    mock_gemini.with_fallbacks.assert_called_once()


def test_get_judge_llm_falls_back_without_google_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "src.workflows.doc_refiner.settings",
        SimpleNamespace(
            validate_runtime=lambda: None,
            google_api_key="",
            gemini_model="gemini-2.5-flash",
            openai_model="gpt-4o-mini",
        ),
    )
    monkeypatch.setattr("src.workflows.doc_refiner.get_resilient_llm", lambda temperature=0.0: "fallback_llm")

    llm, model_name = _get_judge_llm(temperature=0.0)
    assert llm == "fallback_llm"
    assert model_name == "gpt-4o-mini"

    llm, model_name = _get_judge_llm(temperature=0.0)
    assert llm == "fallback_llm"
    assert model_name == "gpt-4o-mini"
