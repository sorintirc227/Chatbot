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
