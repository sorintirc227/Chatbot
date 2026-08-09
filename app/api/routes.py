"""HTTP routes.

The ``/ask-question`` endpoint delegates the whole decision to the semantic
router (``AnswerService``): embed the query, search the knowledge base, and route
to a grounded local answer, a general LLM fallback, or a compliance refusal.
Failures in the upstream language model are surfaced as a clean 502 rather than
an unhandled 500.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_answer_service, require_token
from app.api.schemas import AskRequest, AskResponse
from app.core.exceptions import InvalidModelOutputError, ProviderError
from app.core.router import AnswerService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", tags=["ops"])
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.post(
    "/ask-question",
    response_model=AskResponse,
    dependencies=[Depends(require_token)],
    tags=["faq"],
)
def ask_question(
    payload: AskRequest,
    service: Annotated[AnswerService, Depends(get_answer_service)],
) -> AskResponse:
    """Answer a user question via the semantic router."""
    try:
        result = service.answer(payload.user_question)
    except (ProviderError, InvalidModelOutputError):
        # Expected upstream problems: the provider was unreachable/failing, or it
        # returned output that failed validation. These are not our defects.
        logger.warning("Upstream provider problem while answering.", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The assistant is temporarily unavailable. Please try again.",
        ) from None
    except Exception:
        # Anything else is a defect in this application and must not masquerade
        # as an upstream outage.
        logger.exception("Unhandled error while answering.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error.",
        ) from None

    return AskResponse(
        source=result.source,
        matched_question=result.matched_question,
        answer=result.answer,
        score=round(result.score, 4) if result.score is not None else None,
    )
