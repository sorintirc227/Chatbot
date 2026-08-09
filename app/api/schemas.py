"""API request and response models.

Input bounds (``min_length``/``max_length``) are a first, cheap line of defence:
they reject empty and absurdly long payloads before any embedding or LLM call,
which matters both for cost and for the "exploitive inputs" threat model.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    """A user's question."""

    user_question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The natural-language question to answer.",
    )

    @field_validator("user_question")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        """Strip surrounding whitespace and reject blank input.

        ``min_length`` alone admits strings such as ``" "``, which would then
        cost an embedding call and probably a scope-gate call to establish that
        there is nothing to answer. Rejecting them here keeps that work
        unspent and returns a 422 instead.
        """
        stripped = value.strip()
        if not stripped:
            raise ValueError("Question must contain non-whitespace characters.")
        return stripped


class AskResponse(BaseModel):
    """The answer, annotated with its provenance.

    ``source`` records which routing branch produced the answer:

    * ``local``    — a confident knowledge-base match (answer grounded in it).
    * ``openai``   — in-domain, no confident match: general LLM answer.
    * ``refused``  — out of domain: the compliance refusal message.
    """

    source: str
    matched_question: str | None = None
    answer: str | None = None
    score: float | None = Field(
        default=None,
        description="Cosine similarity of the best local match, for observability.",
    )
