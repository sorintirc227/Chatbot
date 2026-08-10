"""Shared test fixtures.

The offline backends (stub embedder, in-memory store, fake chat model) are
configured through a session-scoped ``monkeypatch`` rather than by mutating the
process environment at import time. This keeps the settings scoped to the test
session and reverts them afterwards, so importing the test package has no global
side effects and test isolation does not depend on import ordering.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings

# Environment applied for the whole test session (offline, no network/API key).
_TEST_ENV = {
    "OPENAI_API_KEY": "test-key-not-used",
    "EMBEDDING_BACKEND": "stub",
    "CHAT_BACKEND": "fake",
    "VECTOR_STORE": "memory",
    "API_TOKEN": "test-token",
    # Verbatim local answers keep the base suite free of any LLM call; the
    # grounded/personalized path is exercised in the router tests with an
    # injected fake chat model.
    "PERSONALIZE_LOCAL_ANSWERS": "false",
    # Chosen to sit in the gap between the stub embedder's score bands rather
    # than close to either: near-verbatim queries land around 0.7, unrelated
    # ones near 0.0-0.15 (hash collisions put a floor under "unrelated", and
    # that floor moves with the vector width). A mid-gap value keeps the suite
    # robust to that. Production thresholds are calibrated separately against
    # real embeddings -- see eval/evaluate.py.
    "SIMILARITY_THRESHOLD": "0.3",
}


@pytest.fixture(scope="session", autouse=True)
def _configure_test_environment() -> Iterator[None]:
    """Apply offline-backend settings for the session, then restore them."""
    monkeypatch = pytest.MonkeyPatch()
    for key, value in _TEST_ENV.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield
    monkeypatch.undo()
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def auth_header() -> dict[str, str]:
    return {"Authorization": "Bearer test-token"}


@pytest.fixture()
def client() -> TestClient:
    # Imported lazily so app construction happens after the environment fixture
    # has configured the offline backends.
    from app.main import create_app

    get_settings.cache_clear()
    return TestClient(create_app())
