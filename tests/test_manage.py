"""Tests for the embedding-management diff logic (no database required)."""

from __future__ import annotations

from app.core.retrieval import content_hash
from app.ingestion.cleaning import curate, indexable, load_raw
from app.ingestion.manage import plan


def _items():
    return indexable(curate(load_raw())[0])


def test_plan_all_new_when_store_empty() -> None:
    items = _items()
    new, changed, unchanged = plan(items, existing={})
    assert len(new) == len(items)
    assert changed == []
    assert unchanged == []


def test_plan_detects_unchanged_and_changed() -> None:
    items = _items()
    # Simulate a store where every entry is present and unchanged...
    existing = {item.id: content_hash(item.embedding_text) for item in items}
    new, changed, unchanged = plan(items, existing)
    assert new == []
    assert changed == []
    assert len(unchanged) == len(items)

    # ...then flip one stored hash to simulate an edited entry.
    edited_id = items[0].id
    existing[edited_id] = "stale-hash"
    new, changed, unchanged = plan(items, existing)
    assert new == []
    assert [c.id for c in changed] == [edited_id]
    assert len(unchanged) == len(items) - 1


def test_plan_detects_new_entries() -> None:
    items = _items()
    # Store knows about everything except the first item.
    existing = {item.id: content_hash(item.embedding_text) for item in items[1:]}
    new, changed, unchanged = plan(items, existing)
    assert [n.id for n in new] == [items[0].id]
    assert changed == []
    assert len(unchanged) == len(items) - 1


def test_model_change_invalidates_unchanged_text() -> None:
    """Swapping embedding model must mark rows stale even if the FAQ text is identical."""
    from app.config import get_settings
    from app.ingestion.manage import embedding_fingerprint

    items = _items()
    old = get_settings().model_copy(update={"embedding_model": "text-embedding-3-small"})
    new_model = get_settings().model_copy(update={"embedding_model": "text-embedding-3-large"})

    old_fp = embedding_fingerprint(old)
    new_fp = embedding_fingerprint(new_model)
    assert old_fp != new_fp

    # Store was written with the old model; text has not changed at all.
    existing = {item.id: content_hash(item.embedding_text, old_fp) for item in items}

    # Same fingerprint -> everything unchanged.
    _, changed, unchanged = plan(items, existing, old_fp)
    assert changed == []
    assert len(unchanged) == len(items)

    # New model -> every row is stale and must be re-embedded.
    _, changed, unchanged = plan(items, existing, new_fp)
    assert len(changed) == len(items)
    assert unchanged == []


def test_dimension_change_invalidates_too() -> None:
    from app.config import get_settings
    from app.ingestion.manage import embedding_fingerprint

    items = _items()
    small = get_settings().model_copy(update={"embedding_dimensions": 1536})
    large = get_settings().model_copy(update={"embedding_dimensions": 3072})

    existing = {
        item.id: content_hash(item.embedding_text, embedding_fingerprint(small)) for item in items
    }
    _, changed, _ = plan(items, existing, embedding_fingerprint(large))
    assert len(changed) == len(items)


def test_force_reembeds_everything_without_deleting() -> None:
    from app.config import get_settings
    from app.ingestion.manage import embedding_fingerprint

    items = _items()
    fp = embedding_fingerprint(get_settings())
    existing = {item.id: content_hash(item.embedding_text, fp) for item in items}

    new, changed, unchanged = plan(items, existing, fp, force=True)
    assert new == []
    assert len(changed) == len(items)
    assert unchanged == []
