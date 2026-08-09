"""Incrementally update embeddings for a collection.

Embeds only entries that are new or whose content changed; unchanged entries are
skipped and existing rows are never deleted. A change of embedding model or
dimensionality also counts as a change, since it invalidates stored vectors.
Use --dry-run to preview the diff, or --force-reembed to rebuild regardless.

    python -m scripts.update_embeddings [--collection default] [--source PATH] [--dry-run]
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
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--force-reembed",
        action="store_true",
        help="Re-embed every entry, even if unchanged (does not delete rows).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    embedder = build_embedder(settings)

    ensure_schema(get_engine())
    items = load_indexable(args.source)
    summary = sync_collection(
        embedder,
        get_sessionmaker(),
        args.collection,
        items,
        settings=settings,
        dry_run=args.dry_run,
        force=args.force_reembed,
    )
    print(summary.render())


if __name__ == "__main__":
    main()
