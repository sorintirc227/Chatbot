"""Application-specific exceptions.

These let the API distinguish *expected* upstream/model problems (which map to a
502) from genuine defects in our own code (which must surface as a 500 rather
than masquerading as an upstream outage).
"""

from __future__ import annotations


class FaqAssistantError(Exception):
    """Base class for errors raised deliberately by this application."""


class ProviderError(FaqAssistantError):
    """An upstream provider (LLM or embedding API) failed or was unreachable."""


class InvalidModelOutputError(FaqAssistantError):
    """The language model returned output that failed validation."""
