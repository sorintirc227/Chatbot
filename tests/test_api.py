"""End-to-end tests for the /ask-question endpoint (offline backends)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_is_public(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_missing_token_is_rejected(client: TestClient) -> None:
    response = client.post("/ask-question", json={"user_question": "hi"})
    assert response.status_code == 401


def test_invalid_token_is_forbidden(client: TestClient) -> None:
    response = client.post(
        "/ask-question",
        json={"user_question": "hi"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 403


def test_empty_question_is_unprocessable(client: TestClient, auth_header: dict[str, str]) -> None:
    response = client.post("/ask-question", json={"user_question": ""}, headers=auth_header)
    assert response.status_code == 422


def test_whitespace_only_question_is_unprocessable(
    client: TestClient, auth_header: dict[str, str]
) -> None:
    """min_length alone admits " "; blank input must not reach the providers."""
    for blank in ("   ", "\t", "\n  \n"):
        response = client.post("/ask-question", json={"user_question": blank}, headers=auth_header)
        assert response.status_code == 422, blank


def test_question_is_stripped_before_use(client: TestClient, auth_header: dict[str, str]) -> None:
    response = client.post(
        "/ask-question",
        json={"user_question": "  restore my account to its default settings  "},
        headers=auth_header,
    )
    assert response.status_code == 200
    assert response.json()["source"] == "local"


def test_local_match_is_returned(client: TestClient, auth_header: dict[str, str]) -> None:
    response = client.post(
        "/ask-question",
        json={"user_question": "restore my account to its default settings"},
        headers=auth_header,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "local"
    assert "restore" in body["matched_question"].lower()
    assert body["answer"]
    assert body["score"] >= 0.3


def test_provider_failure_returns_502(client: TestClient, auth_header: dict[str, str]) -> None:
    from app.api.deps import get_answer_service
    from app.core.exceptions import ProviderError

    class _Down:
        def answer(self, question: str):
            raise ProviderError("simulated upstream outage")

    client.app.dependency_overrides[get_answer_service] = lambda: _Down()
    try:
        response = client.post(
            "/ask-question",
            json={"user_question": "how do I reset my password"},
            headers=auth_header,
        )
    finally:
        client.app.dependency_overrides.clear()

    assert response.status_code == 502
    assert "temporarily unavailable" in response.json()["detail"].lower()


def test_unexpected_defect_returns_500(client: TestClient, auth_header: dict[str, str]) -> None:
    # A bug in our own code must not masquerade as an upstream outage.
    from app.api.deps import get_answer_service

    class _Boom:
        def answer(self, question: str):
            raise RuntimeError("a genuine defect")

    client.app.dependency_overrides[get_answer_service] = lambda: _Boom()
    try:
        response = client.post(
            "/ask-question",
            json={"user_question": "how do I reset my password"},
            headers=auth_header,
        )
    finally:
        client.app.dependency_overrides.clear()

    assert response.status_code == 500


def test_off_topic_question_is_refused(client: TestClient, auth_header: dict[str, str]) -> None:
    # No confident local match -> scope gate -> the default fake chat model
    # classifies as OUT_OF_SCOPE -> compliance refusal.
    response = client.post(
        "/ask-question",
        json={"user_question": "recommend a chocolate cake recipe"},
        headers=auth_header,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "refused"
    assert "cannot answer" in body["answer"].lower()


def test_embedding_provider_failure_returns_502(
    client: TestClient, auth_header: dict[str, str]
) -> None:
    """Embedding outages are upstream problems, not defects: 502, never 500."""
    from app.api.deps import get_embedder
    from app.core.exceptions import ProviderError

    class _FailingEmbedder:
        @property
        def dimensions(self) -> int:
            return 8

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise ProviderError("simulated embedding outage")

        def embed_query(self, text: str) -> list[float]:
            raise ProviderError("simulated embedding outage")

    client.app.dependency_overrides[get_embedder] = lambda: _FailingEmbedder()
    try:
        response = client.post(
            "/ask-question",
            json={"user_question": "how do I reset my password"},
            headers=auth_header,
        )
    finally:
        client.app.dependency_overrides.clear()

    assert response.status_code == 502
