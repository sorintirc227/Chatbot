"""Application entry point.

``create_app`` wires the configured embedder and vector store onto application
state at startup and mounts the routes. A module-level ``app`` is exposed for
``uvicorn app.main:app``; tests call ``create_app`` directly to build isolated
instances.
"""

from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.core.providers import build_chat_model, build_embedder
from app.ingestion.embed import build_store


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.1.0")

    embedder = build_embedder(settings)
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.store = build_store(settings, embedder)
    app.state.chat_model = build_chat_model(settings)

    app.include_router(router)
    return app


app = create_app()
