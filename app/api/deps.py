"""FastAPI dependencies.

Provides bearer-token authentication (bonus 1) and typed accessors for the
objects stored on application state (the embedder and vector store built at
startup). Using ``Depends`` for these keeps handlers thin and makes them trivial
to override in tests.
"""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status
from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings, get_settings
from app.core.providers import Embedder
from app.core.retrieval import VectorStore
from app.core.router import AnswerService


def get_settings_dep() -> Settings:
    """Expose settings as a dependency (overridable in tests)."""
    return get_settings()


def get_store(request: Request) -> VectorStore:
    """Return the vector store built at application startup."""
    return request.app.state.store


def get_embedder(request: Request) -> Embedder:
    """Return the embedder built at application startup."""
    return request.app.state.embedder


def get_chat_model(request: Request) -> BaseChatModel:
    """Return the chat model built at application startup."""
    return request.app.state.chat_model


def get_answer_service(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    store: Annotated[VectorStore, Depends(get_store)],
    chat_model: Annotated[BaseChatModel, Depends(get_chat_model)],
) -> AnswerService:
    """Assemble the router/answer service from injected collaborators.

    Each collaborator is a dependency, so tests can override any one of them
    (notably the chat model) via ``app.dependency_overrides``.
    """
    return AnswerService(
        embedder=embedder,
        store=store,
        chat_model=chat_model,
        settings=settings,
    )


def require_token(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Validate an ``Authorization: Bearer <token>`` header.

    Uses a constant-time comparison to avoid leaking the token via timing.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    provided = authorization.removeprefix("Bearer ").strip()
    expected = settings.api_token.get_secret_value()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid token.",
        )
