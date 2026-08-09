"""SQLAlchemy models for the pgvector-backed knowledge base.

The embedding dimension is read from the environment at import time rather than
from :class:`~app.config.Settings`, so this module can be imported (e.g. by
migration/management scripts) without a fully-populated settings environment.
It must match ``Settings.embedding_dimensions``; both default to 1536 for
``text-embedding-3-small``.
"""

from __future__ import annotations

import os

from pgvector.sqlalchemy import Vector
from sqlalchemy import Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class KBEntry(Base):
    """A single indexed knowledge-base entry with its embedding.

    ``collection`` allows multiple independent knowledge bases to coexist in one
    table (bonus: "adding new collections"). ``content_hash`` lets update
    scripts detect unchanged entries and skip re-embedding them.
    """

    __tablename__ = "kb_entries"
    __table_args__ = (UniqueConstraint("collection", "source_id", name="uq_kb_collection_source"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    collection: Mapped[str] = mapped_column(String(128), default="default", index=True)
    source_id: Mapped[int] = mapped_column(Integer)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64), index=True)
    embedding_text: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
