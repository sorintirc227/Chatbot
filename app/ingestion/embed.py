"""Ingestion pipeline: curate -> embed -> store.

This module ties the curation layer to the embedding provider and the vector
store. It is deliberately backend-agnostic: it operates on the :class:`Embedder`
and :class:`VectorStore` protocols, so the same code path serves the in-memory
test build and the pgvector production build.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from app.core.retrieval import InMemoryVectorStore, VectorRecord
from app.ingestion.cleaning import (
    DEFAULT_KB_PATH,
    CuratedItem,
    curate,
    indexable,
    load_raw,
)

if TYPE_CHECKING:
    from app.config import Settings
    from app.core.providers import Embedder
    from app.core.retrieval import VectorStore


def build_records(embedder: Embedder, items: list[CuratedItem]) -> list[VectorRecord]:
    """Embed the composite text of each curated item into a storable record."""
    embeddings = embedder.embed_documents([item.embedding_text for item in items])
    return [
        VectorRecord(
            source_id=item.id,
            question=item.question,
            answer=item.answer,
            category=item.category,
            embedding_text=item.embedding_text,
            embedding=embedding,
        )
        for item, embedding in zip(items, embeddings, strict=True)
    ]


def ingest(
    store: VectorStore,
    embedder: Embedder,
    kb_path: Path | str = DEFAULT_KB_PATH,
) -> int:
    """Run the full pipeline and write indexable entries into ``store``."""
    curated, _report = curate(load_raw(kb_path))
    records = build_records(embedder, indexable(curated))
    return store.upsert(records)


def build_memory_store(
    embedder: Embedder,
    kb_path: Path | str = DEFAULT_KB_PATH,
) -> InMemoryVectorStore:
    """Build an in-memory store populated from the knowledge base."""
    store = InMemoryVectorStore()
    ingest(store, embedder, kb_path)
    return store


def build_store(settings: Settings, embedder: Embedder) -> VectorStore:
    """Construct the vector store selected by configuration.

    The in-memory store is populated in-process. The pgvector store assumes the
    knowledge base was already ingested out of band (via the management scripts),
    so it merely connects.
    """
    if settings.vector_store == "memory":
        return build_memory_store(embedder)

    from app.core.retrieval import PgVectorStore
    from app.db.session import get_sessionmaker

    return PgVectorStore(get_sessionmaker())
