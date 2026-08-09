"""Create the pgvector schema and embed the knowledge base into a collection.

Idempotent: re-running only embeds new or changed entries.

    python -m scripts.create_embeddings [--collection default] [--source PATH]
"""

from __future__ import annotations

import argparse
import logging

from app.config import get_settings
from app.core.providers import build_embedder
from app.db.session import get_engine, get_sessionmaker
from app.ingestion.cleaning import DEFAULT_KB_PATH
from app.ingestion.manage import ensure_schema, load_indexable, sync_collection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--source", default=str(DEFAULT_KB_PATH))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    embedder = build_embedder(settings)

    ensure_schema(get_engine())
    items = load_indexable(args.source)
    summary = sync_collection(
        embedder, get_sessionmaker(), args.collection, items, settings=settings
    )
    print(summary.render())


if __name__ == "__main__":
    main()
