"""Tests for the knowledge-base curation policy."""

from __future__ import annotations

from app.ingestion.cleaning import build_embedding_text, curate, indexable, load_raw


def test_curation_quarantines_exactly_the_two_junk_entries() -> None:
    curated, report = curate(load_raw())

    assert report.total == 33
    assert report.indexed == 31
    assert report.quarantined == 2

    quarantined_ids = {item.id for item in curated if item.status == "quarantined"}
    assert quarantined_ids == {32, 33}


def test_degenerate_and_plea_entries_have_expected_reasons() -> None:
    curated, _ = curate(load_raw())
    by_id = {item.id: item for item in curated}

    assert "degenerate_question" in by_id[33].quarantine_reasons
    assert "excessive_emoji_answer" in by_id[32].quarantine_reasons
    assert "help_seeking_answer" in by_id[32].quarantine_reasons


def test_sensitive_references_are_flagged() -> None:
    curated, _ = curate(load_raw())
    by_id = {item.id: item for item in curated}

    assert "email" in by_id[16].sensitive_references
    assert "email" in by_id[29].sensitive_references
    assert "api_secret" in by_id[31].sensitive_references


def test_embedding_text_is_composite() -> None:
    raw = load_raw()
    terse = next(item for item in raw if item.question == "Cancel subscription")
    text = build_embedding_text(terse)

    # The terse command and its answer content are both present, which is what
    # makes such entries retrievable from natural user phrasings.
    assert terse.question in text
    assert "billing period" in text


def test_indexable_excludes_quarantined() -> None:
    curated, _ = curate(load_raw())
    assert all(item.status == "indexed" for item in indexable(curated))
    assert len(indexable(curated)) == 31
