"""Lightweight, zero-dependency PII redaction guardrail for pre-LLM prompt scrubbing.

Usage:
    from src.security.pii_guard import pii_redactor

    result = pii_redactor.redact("Email john.doe@acme.com or call +1-415-555-0199")
    # Send result.redacted_text to the LLM
    llm_reply = llm.invoke(result.redacted_text).content
    # Restore placeholders before returning to the Streamlit UI
    final_reply = pii_redactor.restore(llm_reply, result.mapping)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern, Tuple


@dataclass
class RedactionResult:
    """Container for scrubbed text and its reversible token mapping."""
    redacted_text: str
    mapping: Dict[str, str] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def has_pii(self) -> bool:
        return bool(self.mapping)


class PIIRedactor:
    """Regex-based PII redactor with deterministic, reversible placeholders.

    Covers:
      - API keys / bearer tokens
      - Email addresses
      - Credit/debit card-like 13-19 digit sequences
      - US SSN (XXX-XX-XXXX)
      - India PAN (ABCDE1234F)
      - IPv4 addresses
      - Phone numbers (international & local formats)
    """

    DEFAULT_PATTERNS: List[Tuple[str, Pattern[str]]] = [
        ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{35}|Bearer\s+[A-Za-z0-9\-._~+/]+=*)")),
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
        ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
        ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
        ("CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
        ("IPV4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
        ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)")),
    ]

    def __init__(self, patterns: List[Tuple[str, Pattern[str]]] | None = None) -> None:
        self.patterns = patterns if patterns is not None else self.DEFAULT_PATTERNS

    def redact(self, text: str) -> RedactionResult:
        """Replace detected PII entities with reversible placeholders like <EMAIL_1>."""
        if not text:
            return RedactionResult(redacted_text=text)

        mapping: Dict[str, str] = {}
        reverse_map: Dict[str, str] = {}
        counts: Dict[str, int] = {}
        scrubbed = text

        for label, pattern in self.patterns:
            def _replace(match: re.Match[str], _label: str = label) -> str:
                raw_value = match.group(0)
                if raw_value in reverse_map:
                    return reverse_map[raw_value]
                idx = counts.get(_label, 0) + 1
                counts[_label] = idx
                token = f"<{_label}_{idx}>"
                mapping[token] = raw_value
                reverse_map[raw_value] = token
                return token

            scrubbed = pattern.sub(_replace, scrubbed)

        return RedactionResult(redacted_text=scrubbed, mapping=mapping, counts=counts)

    def restore(self, text: str, mapping: Dict[str, str]) -> str:
        """Restore placeholder tokens back to original values in the final output."""
        if not text or not mapping:
            return text
        restored = text
        for token, original in mapping.items():
            restored = restored.replace(token, original)
        return restored


# Shared default singleton
pii_redactor = PIIRedactor()
