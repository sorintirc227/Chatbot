"""Ingest a knowledge-base file into a new named collection.

Multiple independent knowledge bases can coexist in one table, keyed by
collection. Reuses the same curate -> embed -> upsert path as the default build.

    python -m scripts.add_collection --collection NAME --source PATH
"""

from __future__ import annotations

import argparse
import logging

from app.config import get_settings
from app.core.providers import build_embedder
from app.db.session import get_engine, get_sessionmaker
from app.ingestion.manage import ensure_schema, load_indexable, sync_collection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--source", required=True)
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
