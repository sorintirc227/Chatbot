"""Embedding-database management.

A single :func:`sync_collection` does the real work — curate, diff against what is
already stored (by ``content_hash``), embed only new or changed entries, and
upsert them — and the three CLI scripts in ``scripts/`` are thin wrappers over it.

On the scale of this challenge a full re-embed costs a fraction of a cent, so the
hash-diff is not about saving money. It exists so re-ingestion is **idempotent**
and, at production scale, avoids re-embedding unchanged rows — which matters for
API rate limits and index availability, not price. Deletions are intentionally
out of scope: entries removed from the source file are left in place ("update
without deleting existing ones").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import select, text

from app.core.retrieval import PgVectorStore, content_hash
from app.ingestion.cleaning import CuratedItem, curate, indexable, load_raw
from app.ingestion.embed import build_records

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy import Engine
    from sqlalchemy.orm import Session

    from app.config import Settings
    from app.core.providers import Embedder


@dataclass(frozen=True)
class SyncSummary:
    """Outcome of a sync, including how many embeddings were actually computed."""

    collection: str
    new: int
    changed: int
    unchanged: int
    embedded: int
    dry_run: bool

    def render(self) -> str:
        prefix = "[dry-run] " if self.dry_run else ""
        return (
            f"{prefix}collection={self.collection!r} "
            f"new={self.new} changed={self.changed} unchanged={self.unchanged} "
            f"embeddings_computed={self.embedded} "
            f"(skipped {self.unchanged} unchanged)"
        )


def ensure_schema(engine: Engine) -> None:
    """Create the pgvector extension and tables if they do not exist.

    Also guards against the one silent inconsistency in this design: the ORM
    column width is fixed at import time from ``EMBEDDING_DIMENSIONS`` while the
    embedder uses ``Settings.embedding_dimensions``. If the two disagree, fail
    loudly here rather than on an opaque insert error later.
    """
    from app.config import get_settings
    from app.db.models import EMBEDDING_DIM, Base

    configured = get_settings().embedding_dimensions
    if configured != EMBEDDING_DIM:
        raise ValueError(
            f"Embedding dimension mismatch: settings={configured} but the table "
            f"column is {EMBEDDING_DIM}. Set EMBEDDING_DIMENSIONS in the "
            f"environment before import so both agree. Note that changing the "
            f"dimensionality of an existing table is a schema migration: "
            f"create_all() only creates missing tables, it will not alter the "
            f"vector column, so the collection must be migrated or recreated."
        )

    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)


def load_indexable(source: Path | str) -> list[CuratedItem]:
    """Curate ``source`` and return only the entries that should be indexed."""
    curated, _report = curate(load_raw(source))
    return indexable(curated)


def embedding_fingerprint(settings: Settings) -> str:
    """Identify the embedding configuration a stored vector was produced with.

    Any change here (backend, model, dimensionality) invalidates existing
    vectors, because the same text embedded by a different model is a different
    vector and is not comparable to its neighbours.
    """
    return (
        f"{settings.embedding_backend}|{settings.embedding_model}|{settings.embedding_dimensions}"
    )


def _existing_hashes(session: Session, collection: str) -> dict[int, str]:
    from app.db.models import KBEntry

    rows = session.execute(
        select(KBEntry.source_id, KBEntry.content_hash).where(KBEntry.collection == collection)
    ).all()
    # Built explicitly rather than via dict(rows): SQLAlchemy Row objects are
    # tuple-like at runtime but are not typed as tuples.
    return {row.source_id: row.content_hash for row in rows}


def plan(
    items: list[CuratedItem],
    existing: dict[int, str],
    fingerprint: str = "",
    *,
    force: bool = False,
) -> tuple[list[CuratedItem], list[CuratedItem], list[CuratedItem]]:
    """Split ``items`` into (new, changed, unchanged) against stored hashes.

    ``force`` treats every already-stored entry as changed, which re-embeds the
    collection without deleting it — useful when something outside the
    fingerprint has changed.
    """
    new: list[CuratedItem] = []
    changed: list[CuratedItem] = []
    unchanged: list[CuratedItem] = []
    for item in items:
        previous = existing.get(item.id)
        if previous is None:
            new.append(item)
        elif force or previous != content_hash(item.embedding_text, fingerprint):
            changed.append(item)
        else:
            unchanged.append(item)
    return new, changed, unchanged


def sync_collection(
    embedder: Embedder,
    session_factory: Callable[[], Session],
    collection: str,
    items: list[CuratedItem],
    *,
    settings: Settings | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> SyncSummary:
    """Embed and upsert only new/changed entries; leave unchanged rows untouched."""
    from app.config import get_settings

    resolved = settings or get_settings()
    fingerprint = embedding_fingerprint(resolved)

    with session_factory() as session:
        existing = _existing_hashes(session, collection)

    new, changed, unchanged = plan(items, existing, fingerprint, force=force)
    to_embed = new + changed

    if not dry_run and to_embed:
        records = build_records(embedder, to_embed)
        # The same fingerprint is used for writing, so a subsequent diff of an
        # untouched collection reports everything as unchanged.
        PgVectorStore(session_factory, collection, fingerprint).upsert(records)

    return SyncSummary(
        collection=collection,
        new=len(new),
        changed=len(changed),
        unchanged=len(unchanged),
        embedded=0 if dry_run else len(to_embed),
        dry_run=dry_run,
    )
