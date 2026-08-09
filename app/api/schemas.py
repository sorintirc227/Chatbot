"""API request and response models.

Input bounds (``min_length``/``max_length``) are a first, cheap line of defence:
they reject empty and absurdly long payloads before any embedding or LLM call,
which matters both for cost and for the "exploitive inputs" threat model.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """A user's question."""

    user_question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The natural-language question to answer.",
    )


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
