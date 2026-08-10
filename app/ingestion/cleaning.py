"""Curation of the raw FAQ knowledge base into an indexable form.

Design principle
----------------
The raw knowledge base (``data/knowledge_base.json``) is treated as **immutable
input**. Every cleanup step is expressed here as *code*, so the transformation
from raw data to indexed data is reproducible and auditable rather than the
result of hand-editing the source file. A reviewer can read the rules below and
re-derive the exact indexed corpus.

The raw data deliberately contains "gotchas" that mirror a real support corpus.
This module applies three kinds of automated treatment:

1. **Quarantine** — degenerate entries that must never enter the vector index,
   because they would act as poor nearest neighbours for genuine queries:

   * ``"x"``: a one-character question with no semantic content.
   * the ``"help!!! ... my account is locked"`` entry: its "answer" is itself a
     user's plea (``"pls help me unlock it ASAP!!!"``), not a resolution, so any
     real "my account is locked" query would retrieve nonsense.

2. **Normalization** — build the text that is actually embedded. Roughly a
   third of the source "questions" are terse commands ("Cancel subscription",
   "Edit avatar?") rather than natural questions, creating an asymmetry with how
   users phrase queries. We therefore embed a *composite* representation
   (question + answer). This keeps terse entries retrievable via their answer
   content, and is A/B-tested against a question-only baseline in the eval
   harness so the choice is measured, not asserted.

3. **Sensitive-reference flagging** — several answers embed planted artefacts
   (an API-key pattern, contact emails). They are harmless in isolation, but
   once the grounded-generation path feeds retrieved answers into the LLM they
   define a *retrieval-injection* surface. We flag them during curation as an
   audit signal, reported in the ingestion summary; the flag is not persisted and
   nothing consumes it at query time. At runtime the protection is structural
   instead: the grounded prompt treats *all* retrieved content as untrusted data
   regardless of this flag.

Deliberate non-goal
-------------------
Detecting *semantic* near-duplicates (e.g. "deactivate account" vs.
"delete account and data", which carry different consequences) is not a lexical
problem; it is deferred to the embedding/eval layer and pinned by golden-dataset
tests. A cheap lexical duplicate-candidate check is included here only to
surface obvious overlaps in the curation report.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# --- Curation thresholds (documented, tunable constants) -------------------

#: Questions shorter than this (after stripping) carry no semantic content.
MIN_QUESTION_CHARS = 3

#: An answer with at least this many emoji is treated as non-substantive.
EMOJI_QUARANTINE_THRESHOLD = 3

#: Tokens that mark an "answer" as a help-seeking plea rather than a resolution.
PLEA_TOKENS = frozenset({"pls", "asap"})

#: Lexical Jaccard at or above this flags a *candidate* (not confirmed) duplicate.
DUPLICATE_JACCARD_THRESHOLD = 0.5

# Broad emoji coverage: symbols/pictographs, transport/misc, dingbats, flags.
_EMOJI_RE = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f1e6-\U0001f1ff]")

# Patterns for planted sensitive references inside answers.
_SENSITIVE_PATTERNS: dict[str, re.Pattern[str]] = {
    "api_secret": re.compile(r"sk[_-](?:live|proj|test)", re.IGNORECASE),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}

# A tiny stopword set for lexical duplicate detection only.
_STOPWORDS = frozenset(
    {"a", "an", "the", "to", "my", "i", "do", "how", "can", "is", "it", "of", "for"}
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_KB_PATH = Path(__file__).resolve().parents[2] / "data" / "knowledge_base.json"


class RawItem(BaseModel):
    """A single knowledge-base entry exactly as provided in the source file."""

    question: str
    answer: str
    category: str


class CuratedItem(BaseModel):
    """A curated entry with its indexing decision and derived fields."""

    id: int = Field(..., description="Stable 1-based index into the raw file.")
    question: str
    answer: str
    category: str
    embedding_text: str = Field(..., description="Composite text that is embedded.")
    status: Literal["indexed", "quarantined"]
    quarantine_reasons: list[str] = Field(default_factory=list)
    sensitive_references: list[str] = Field(default_factory=list)
    duplicate_candidate_ids: list[int] = Field(default_factory=list)


@dataclass
class CurationReport:
    """Human-readable summary of the curation pass, for logs and the README."""

    total: int
    indexed: int
    quarantined: int
    quarantined_detail: list[tuple[int, str, list[str]]] = field(default_factory=list)
    sensitive_detail: list[tuple[int, list[str]]] = field(default_factory=list)
    duplicate_pairs: list[tuple[int, int, float]] = field(default_factory=list)

    def render(self) -> str:
        """Return a compact multi-line summary."""
        lines = [
            f"Curation report: {self.indexed}/{self.total} indexed, "
            f"{self.quarantined} quarantined.",
        ]
        if self.quarantined_detail:
            lines.append("Quarantined:")
            lines += [
                f"  #{i} {q!r} -> {', '.join(reasons)}" for i, q, reasons in self.quarantined_detail
            ]
        if self.sensitive_detail:
            lines.append("Sensitive references (treated as data at generation time):")
            lines += [f"  #{i}: {', '.join(kinds)}" for i, kinds in self.sensitive_detail]
        if self.duplicate_pairs:
            lines.append("Lexical duplicate candidates:")
            lines += [f"  #{a} ~ #{b} (jaccard={j:.2f})" for a, b, j in self.duplicate_pairs]
        return "\n".join(lines)


def load_raw(path: Path | str = DEFAULT_KB_PATH) -> list[RawItem]:
    """Load and validate the raw knowledge base from ``path``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [RawItem(**item) for item in payload["knowledge_base_items"]]


def build_embedding_text(item: RawItem) -> str:
    """Compose the text that will be embedded for ``item``.

    We embed question + answer together. This is robust to the terse,
    command-style "questions" in the corpus (e.g. "Cancel subscription"), which
    on their own embed poorly relative to how users actually phrase queries.
    ``category`` is intentionally kept as structured metadata rather than mixed
    into the embedded text.
    """
    return f"{item.question.strip()}\n\n{item.answer.strip()}"


def _count_emoji(text: str) -> int:
    return len(_EMOJI_RE.findall(text))


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def quarantine_reasons(item: RawItem) -> list[str]:
    """Return the reasons ``item`` should be excluded from the index, if any.

    Each rule is independent and additive so the report can show *why* an entry
    was dropped. An empty list means the entry is safe to index.
    """
    reasons: list[str] = []
    if len(item.question.strip()) < MIN_QUESTION_CHARS:
        reasons.append("degenerate_question")
    if _count_emoji(item.answer) >= EMOJI_QUARANTINE_THRESHOLD:
        reasons.append("excessive_emoji_answer")
    if _tokenize(item.answer) & PLEA_TOKENS:
        reasons.append("help_seeking_answer")
    return reasons


def sensitive_references(text: str) -> list[str]:
    """Return the kinds of planted sensitive reference found in ``text``."""
    return [kind for kind, pattern in _SENSITIVE_PATTERNS.items() if pattern.search(text)]


def _lexical_duplicate_pairs(items: list[RawItem]) -> list[tuple[int, int, float]]:
    """Flag obvious lexical overlaps between questions (informational only)."""
    token_sets = [(_tokenize(item.question)) for item in items]
    pairs: list[tuple[int, int, float]] = []
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            ta, tb = token_sets[a], token_sets[b]
            if not ta or not tb:
                continue
            jaccard = len(ta & tb) / len(ta | tb)
            if jaccard >= DUPLICATE_JACCARD_THRESHOLD:
                pairs.append((a + 1, b + 1, jaccard))
    return pairs


def curate(raw: list[RawItem]) -> tuple[list[CuratedItem], CurationReport]:
    """Apply the full curation policy and return curated items plus a report."""
    duplicate_pairs = _lexical_duplicate_pairs(raw)
    dup_map: dict[int, list[int]] = {}
    for a, b, _ in duplicate_pairs:
        dup_map.setdefault(a, []).append(b)
        dup_map.setdefault(b, []).append(a)

    curated: list[CuratedItem] = []
    report = CurationReport(total=len(raw), indexed=0, quarantined=0)

    for offset, item in enumerate(raw):
        item_id = offset + 1
        reasons = quarantine_reasons(item)
        refs = sensitive_references(item.answer)
        status: Literal["indexed", "quarantined"] = "quarantined" if reasons else "indexed"

        curated.append(
            CuratedItem(
                id=item_id,
                question=item.question,
                answer=item.answer,
                category=item.category,
                embedding_text=build_embedding_text(item),
                status=status,
                quarantine_reasons=reasons,
                sensitive_references=refs,
                duplicate_candidate_ids=sorted(dup_map.get(item_id, [])),
            )
        )

        if reasons:
            report.quarantined += 1
            report.quarantined_detail.append((item_id, item.question, reasons))
        else:
            report.indexed += 1
        if refs:
            report.sensitive_detail.append((item_id, refs))

    report.duplicate_pairs = duplicate_pairs
    return curated, report


def indexable(items: list[CuratedItem]) -> list[CuratedItem]:
    """Return only the items that passed curation and should be embedded."""
    return [item for item in items if item.status == "indexed"]


def main() -> None:
    """Print the curation report for the bundled knowledge base."""
    curated, report = curate(load_raw())
    print(report.render())


if __name__ == "__main__":
    main()
