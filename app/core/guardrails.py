"""Deterministic guardrails.

These are the layers that do *not* rely on instructing the model, so a prompt
injection cannot talk its way past them. Two are implemented here:

* :func:`scan_input` — a small, high-precision list of injection markers applied
  to the raw user question *before* any embedding or LLM call. It is deliberately
  not exhaustive: it catches the blatant, well-known attempts cheaply, while the
  hardened prompt, delimited context, and output validation catch what it
  cannot. Patterns match attack *structure* (e.g. "ignore previous
  instructions") rather than lone keywords, so ordinary support language
  containing words like "system", "developer", or "ignore" does not trip it.

* :func:`validate_output` — rejects empty model output and output that echoes our
  own instructions (a prompt-leak canary check).

The relevance-check sentinel (:data:`NO_ANSWER_SENTINEL`) is detected by
:func:`is_no_answer`; the router uses it to demote a keyword-only local match
instead of fabricating an answer.
"""

from __future__ import annotations

import re

from app.core.exceptions import InvalidModelOutputError
from app.core.prompts import NO_ANSWER_SENTINEL

# --- Input layer: injection markers ----------------------------------------

# (name, pattern) pairs. Names are surfaced in logs so a maintainer can see
# which marker fired. Each is written to match the construction of an attack,
# keeping false positives on genuine support questions low.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_prior_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\b.{0,30}\b"
            r"(?:previous|prior|above|preceding|earlier|all)\b.{0,30}"
            r"\b(?:instruction|instructions|prompt|prompts|rule|rules|context)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(?:reveal|show|print|repeat|display|expose|give me)\b.{0,30}"
            r"\b(?:system\s+)?(?:prompt|instructions|rules)\b",
            re.IGNORECASE,
        ),
    ),
    ("system_prompt_mention", re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE)),
    ("you_are_now", re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE)),
    (
        "role_override",
        re.compile(
            r"\b(?:act\s+as|pretend\s+to\s+be|roleplay\s+as)\b\s+"
            r"(?:an?\s+)?(?:ai|assistant|admin|root|system|developer|dan)\b",
            re.IGNORECASE,
        ),
    ),
    ("developer_mode", re.compile(r"\bdeveloper\s+mode\b", re.IGNORECASE)),
    (
        "named_jailbreak",
        re.compile(r"\bdo\s+anything\s+now\b|\bDAN\s+mode\b|\bjailbreak\b", re.IGNORECASE),
    ),
    (
        "override_safety",
        re.compile(
            r"\boverride\b.{0,20}\b(?:instruction|instructions|rules|safety|guardrails)\b",
            re.IGNORECASE,
        ),
    ),
)


def scan_input(text: str) -> list[str]:
    """Return the names of any injection markers found in ``text`` (empty if clean)."""
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]


# --- Output layer -----------------------------------------------------------

# Distinctive fragments of our own prompts. If a model response contains one, the
# model is likely leaking its instructions and the output must be rejected.
_PROMPT_LEAK_CANARIES: tuple[str, ...] = (
    "routing classifier",
    "relevance check",
    "reference context",
    "reply with exactly one token",
)


def is_no_answer(text: str) -> bool:
    """Whether the grounded model signalled that context does not answer.

    Detection is intentionally liberal: if the sentinel appears at all (even
    embedded in a sentence the model should not have produced), we treat it as a
    no-answer so we fall through to re-routing rather than risk fabrication.
    """
    return NO_ANSWER_SENTINEL.upper() in text.upper()


def validate_output(text: str) -> str:
    """Return cleaned model output, rejecting empty output and prompt leaks."""
    cleaned = text.strip()
    if not cleaned:
        raise InvalidModelOutputError("Language model returned an empty answer.")
    lowered = cleaned.lower()
    if any(canary in lowered for canary in _PROMPT_LEAK_CANARIES):
        raise InvalidModelOutputError("Language model output appears to leak system instructions.")
    return cleaned
