"""Unit tests for reversible PII redaction guardrail (src/security/pii_guard.py)."""

from src.security.pii_guard import PIIRedactor, pii_redactor


def test_empty_and_clean_text():
    empty_res = pii_redactor.redact("")
    assert empty_res.redacted_text == ""
    assert not empty_res.has_pii
    assert empty_res.mapping == {}

    clean = "Please reset my VPN password after Monday maintenance."
    clean_res = pii_redactor.redact(clean)
    assert clean_res.redacted_text == clean
    assert not clean_res.has_pii


def test_redacts_and_restores_multiple_pii_types():
    sample = (
        "Contact jane.doe@company.com or john.smith@acme.org. "
        "Phone: +1-415-555-0199. IP: 10.20.30.40. "
        "SSN: 123-45-6789. PAN: ABCDE1234F."
    )
    result = pii_redactor.redact(sample)
    assert result.has_pii
    assert "jane.doe@company.com" not in result.redacted_text
    assert "john.smith@acme.org" not in result.redacted_text
    assert "+1-415-555-0199" not in result.redacted_text
    assert "10.20.30.40" not in result.redacted_text
    assert "123-45-6789" not in result.redacted_text
    assert "ABCDE1234F" not in result.redacted_text

    assert "<EMAIL_1>" in result.redacted_text
    assert "<EMAIL_2>" in result.redacted_text
    assert "<IPV4_1>" in result.redacted_text
    assert "<SSN_1>" in result.redacted_text
    assert "<PAN_1>" in result.redacted_text

    restored = pii_redactor.restore(result.redacted_text, result.mapping)
    assert restored == sample


def test_repeated_identical_pii_reuses_same_placeholder():
    redactor = PIIRedactor()
    text = "Email ops@acme.com and CC ops@acme.com."
    res = redactor.redact(text)
    assert res.redacted_text == "Email <EMAIL_1> and CC <EMAIL_1>."
    assert len(res.mapping) == 1
    assert res.restore if hasattr(res, "restore") else redactor.restore(res.redacted_text, res.mapping) == text


def test_redacts_api_keys_and_bearer_tokens():
    text = "Use sk-1234567890abcdefghijklmnop or Bearer eyJhbGciOiJIUzI1NiJ9.abc.def"
    res = pii_redactor.redact(text)
    assert "<API_KEY_1>" in res.redacted_text
    assert "<API_KEY_2>" in res.redacted_text
    assert "sk-1234567890abcdefghijklmnop" not in res.redacted_text
    assert pii_redactor.restore(res.redacted_text, res.mapping) == text
