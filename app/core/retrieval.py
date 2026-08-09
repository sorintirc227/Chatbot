"""Vector storage and similarity search.

Retrieval sits behind a :class:`VectorStore` protocol so the rest of the system
never depends on a concrete backend. Two implementations are provided:

* :class:`PgVectorStore` — the production/bonus backend (PostgreSQL + pgvector).
* :class:`InMemoryVectorStore` — a pure-Python cosine store used for fast,
  hermetic tests and offline development.

Similarity is reported as cosine *similarity* in ``[-1, 1]`` (higher is closer),
computed as ``1 - cosine_distance`` on the pgvector side to keep a single,
intuitive convention across backends.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


@dataclass(frozen=True)
class VectorRecord:
    """A knowledge-base entry together with its embedding, ready to store."""

    source_id: int
    question: str
    answer: str
    category: str
    embedding_text: str
    embedding: list[float]


@dataclass(frozen=True)
class SearchHit:
    """A retrieved entry and its similarity to the query."""

    source_id: int
    question: str
    answer: str
    category: str
    score: float


class VectorStore(Protocol):
    """The unit of pluggability for similarity search."""

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        """Insert or update records. Returns the number written."""
        ...

    def search(self, embedding: list[float], top_k: int) -> list[SearchHit]:
        """Return the ``top_k`` most similar entries, most similar first."""
        ...


def content_hash(text: str, fingerprint: str = "") -> str:
    """Stable hash identifying *how* a stored vector was produced.

    The hash covers the embedding text **and** a ``fingerprint`` describing the
    embedding configuration (backend, model, dimensionality). Hashing the text
    alone would make a model swap invisible to the incremental sync: the FAQ
    wording would be unchanged, every row would look up to date, and the store
    would silently keep vectors from the previous model. Including the
    configuration means changing the model or its dimensionality correctly marks
    every row as stale.
    """
    from hashlib import sha256

    return sha256(f"{fingerprint}\x00{text}".encode()).hexdigest()


class InMemoryVectorStore:
    """Cosine search over an in-process list. Backend-free; ideal for tests."""

    def __init__(self) -> None:
        self._records: dict[int, VectorRecord] = {}

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        for record in records:
            self._records[record.source_id] = record
        return len(records)

    def search(self, embedding: list[float], top_k: int) -> list[SearchHit]:
        if not self._records:
            return []

        records = list(self._records.values())
        matrix = np.array([record.embedding for record in records], dtype=float)
        query = np.asarray(embedding, dtype=float)

        denominators = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
        similarities = np.divide(
            matrix @ query,
            denominators,
            out=np.zeros(len(records)),
            where=denominators != 0,
        )

        order = np.argsort(-similarities)[:top_k]
        return [
            SearchHit(
                source_id=records[i].source_id,
                question=records[i].question,
                answer=records[i].answer,
                category=records[i].category,
                score=float(similarities[i]),
            )
            for i in order
        ]

    def __len__(self) -> int:
        return len(self._records)


class PgVectorStore:
    """Similarity search backed by PostgreSQL + pgvector.

    Upserts are keyed on ``(collection, source_id)`` and carry a ``content_hash``
    so a later management script can skip re-embedding unchanged entries
    (token-efficient updates, bonus 4). Search uses pgvector's cosine-distance
    operator and converts to similarity for a consistent convention.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session],
        collection: str = "default",
        fingerprint: str = "",
    ) -> None:
        self._session_factory = session_factory
        self._collection = collection
        # Must match the fingerprint used when diffing (see ingestion.manage),
        # otherwise stored and recomputed hashes could never agree.
        self._fingerprint = fingerprint

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        from sqlalchemy.dialects.postgresql import insert

        from app.db.models import KBEntry

        if not records:
            return 0

        rows = [
            {
                "collection": self._collection,
                "source_id": record.source_id,
                "question": record.question,
                "answer": record.answer,
                "category": record.category,
                "embedding_text": record.embedding_text,
                "content_hash": content_hash(record.embedding_text, self._fingerprint),
                "embedding": record.embedding,
            }
            for record in records
        ]

        statement = insert(KBEntry).values(rows)
        statement = statement.on_conflict_do_update(
            index_elements=[KBEntry.collection, KBEntry.source_id],
            set_={
                "question": statement.excluded.question,
                "answer": statement.excluded.answer,
                "category": statement.excluded.category,
                "embedding_text": statement.excluded.embedding_text,
                "content_hash": statement.excluded.content_hash,
                "embedding": statement.excluded.embedding,
            },
        )

        with self._session_factory() as session:
            session.execute(statement)
            session.commit()
        return len(rows)

    def search(self, embedding: list[float], top_k: int) -> list[SearchHit]:
        from sqlalchemy import select

        from app.db.models import KBEntry

        distance = KBEntry.embedding.cosine_distance(embedding).label("distance")
        statement = (
            select(KBEntry, distance)
            .where(KBEntry.collection == self._collection)
            .order_by(distance)
            .limit(top_k)
        )

        with self._session_factory() as session:
            rows = session.execute(statement).all()

        return [
            SearchHit(
                source_id=entry.source_id,
                question=entry.question,
                answer=entry.answer,
                category=entry.category,
                score=1.0 - float(dist),
            )
            for entry, dist in rows
        ]
