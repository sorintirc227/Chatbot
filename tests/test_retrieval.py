"""Tests for similarity search and the in-memory store."""

from __future__ import annotations

from app.core.providers import StubEmbedder
from app.core.retrieval import InMemoryVectorStore, VectorRecord
from app.ingestion.embed import build_memory_store


def test_in_memory_upsert_is_idempotent_by_source_id() -> None:
    store = InMemoryVectorStore()
    record = VectorRecord(1, "q", "a", "cat", "q a", [1.0, 0.0])
    store.upsert([record])
    store.upsert([record])
    assert len(store) == 1


def test_retrieval_ranks_relevant_entry_first() -> None:
    store = build_memory_store(StubEmbedder())
    embedder = StubEmbedder()

    # A lexically-unique, near-verbatim query. We assert the plumbing (correct
    # entry retrieved, ordered by score); semantic-quality judgments live in the
    # eval harness, which runs against real embeddings.
    query = embedder.embed_query("restore my account to its default settings")
    hits = store.search(query, top_k=5)

    top = hits[0]
    assert top.source_id == 3
    assert "restore" in top.question.lower()
    # Hits are returned in non-increasing similarity order.
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_off_topic_query_scores_low() -> None:
    store = build_memory_store(StubEmbedder())
    embedder = StubEmbedder()

    on_topic = store.search(embedder.embed_query("reset my password"), top_k=1)[0]
    off_topic = store.search(embedder.embed_query("chocolate cake recipe"), top_k=1)[0]

    assert on_topic.score > off_topic.score


def test_openai_embedder_translates_client_failures() -> None:
    """Raw client exceptions become ProviderError at the embedding boundary."""
    import pytest

    from app.core.exceptions import ProviderError
    from app.core.providers import OpenAIEmbedder

    def boom() -> list[float]:
        raise RuntimeError("connection reset")

    # _call is a staticmethod, so the translation can be exercised without
    # constructing a client or holding an API key.
    with pytest.raises(ProviderError, match="Embedding request failed"):
        OpenAIEmbedder._call(boom)

    # ProviderError raised inside (e.g. the dimension check) passes through
    # unchanged rather than being double-wrapped.
    def already_provider_error() -> list[float]:
        raise ProviderError("dimension mismatch")

    with pytest.raises(ProviderError, match="dimension mismatch"):
        OpenAIEmbedder._call(already_provider_error)
