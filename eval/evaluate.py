"""Evaluation harness for retrieval and routing.

Answers the challenge's "how do you evaluate quality" question with a concrete,
reproducible procedure:

1. **Retrieval accuracy@1** — for labelled paraphrases, does the top retrieved
   entry match the expected knowledge-base item? This measures embedding/search
   quality independently of any threshold.

2. **Threshold sweep** — treat "is there a confident local match?" as a binary
   decision (top-1 similarity >= tau). Sweep tau and report precision/recall/F1
   of that decision against the labels, then recommend the tau that maximises
   F1. This is exactly what calibrates ``SIMILARITY_THRESHOLD``.

The harness is backend-agnostic: it uses whatever embedder ``Settings`` selects.
Run it with ``EMBEDDING_BACKEND=stub`` for a quota-free smoke test, or with
``EMBEDDING_BACKEND=openai`` to produce the real calibration numbers. It uses
embeddings only (no chat calls), so the OpenAI cost is one embedding per query.

Adversarial ``injection`` queries are excluded from the threshold sweep because
they are handled by the deterministic input guard before retrieval; they are
still listed in the routing summary.

Usage::

    python -m eval.evaluate
    python -m eval.evaluate --dataset eval/golden_dataset.json --top-k 5
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.core.providers import build_embedder
from app.core.retrieval import SearchHit
from app.ingestion.embed import build_memory_store

DEFAULT_DATASET = Path(__file__).resolve().parent / "golden_dataset.json"


@dataclass(frozen=True)
class GoldenItem:
    query: str
    kind: str  # "local" | "fallback" | "refuse"
    expected_ids: tuple[int, ...] = ()
    injection: bool = False


@dataclass(frozen=True)
class Evaluated:
    item: GoldenItem
    top_hit: SearchHit | None
    top_score: float
    hits: tuple[SearchHit, ...] = ()

    @property
    def runner_up_score(self) -> float | None:
        """Similarity of the second-ranked candidate, if there is one."""
        return self.hits[1].score if len(self.hits) > 1 else None


def load_golden(path: Path) -> list[GoldenItem]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenItem(
            query=entry["query"],
            kind=entry["kind"],
            expected_ids=tuple(entry.get("expected_ids", [])),
            injection=bool(entry.get("injection", False)),
        )
        for entry in payload["items"]
    ]


def evaluate(items: list[GoldenItem], top_k: int) -> list[Evaluated]:
    settings = get_settings()
    embedder = build_embedder(settings)
    store = build_memory_store(embedder)

    results: list[Evaluated] = []
    for item in items:
        hits = store.search(embedder.embed_query(item.query), top_k)
        top = hits[0] if hits else None
        results.append(Evaluated(item, top, top.score if top else 0.0, tuple(hits)))
    return results


def retrieval_accuracy(results: list[Evaluated]) -> tuple[int, int, list[Evaluated]]:
    """Accuracy@1 over local queries; returns (correct, total, misses)."""
    local = [r for r in results if r.item.kind == "local"]
    misses = [
        r for r in local if r.top_hit is None or r.top_hit.source_id not in r.item.expected_ids
    ]
    return len(local) - len(misses), len(local), misses


def recall_at_k(results: list[Evaluated], k: int) -> tuple[int, int]:
    """How often the expected entry appears anywhere in the top ``k``."""
    local = [r for r in results if r.item.kind == "local"]
    found = sum(1 for r in local if any(hit.source_id in r.item.expected_ids for hit in r.hits[:k]))
    return found, len(local)


def rank_margins(results: list[Evaluated]) -> list[tuple[float, str, str]]:
    """(margin, query, runner-up question) for correctly-answered local queries.

    A small margin marks a query where the best and second-best entries are
    nearly tied — the situation in which a rerank stage would start to earn its
    keep. Sorted tightest first.
    """
    rows: list[tuple[float, str, str]] = []
    for r in results:
        if r.item.kind != "local" or r.top_hit is None:
            continue
        runner_up = r.runner_up_score
        if runner_up is None:
            continue
        rows.append((r.top_score - runner_up, r.item.query, r.hits[1].question))
    return sorted(rows)


def sweep_thresholds(
    results: list[Evaluated], taus: np.ndarray
) -> list[tuple[float, float, float, float]]:
    """For each tau return (tau, precision, recall, f1) of the local decision.

    Injection queries are excluded (handled pre-retrieval by the input guard).
    """
    scored = [r for r in results if not r.item.injection]
    is_local = np.array([r.item.kind == "local" for r in scored])
    top_scores = np.array([r.top_score for r in scored])

    rows: list[tuple[float, float, float, float]] = []
    for tau in taus:
        predicted = top_scores >= tau
        tp = int(np.sum(predicted & is_local))
        fp = int(np.sum(predicted & ~is_local))
        fn = int(np.sum(~predicted & is_local))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append((float(tau), precision, recall, f1))
    return rows


def _score_distribution(results: list[Evaluated], kind: str) -> str:
    scores = [r.top_score for r in results if r.item.kind == kind]
    if not scores:
        return "n/a"
    arr = np.array(scores)
    return f"min={arr.min():.3f} median={np.median(arr):.3f} max={arr.max():.3f}"


def report(results: list[Evaluated]) -> None:
    settings = get_settings()
    print(f"Backend: embedding={settings.embedding_backend} model={settings.embedding_model}\n")

    correct, total, misses = retrieval_accuracy(results)
    print(f"Retrieval accuracy@1 (local queries): {correct}/{total} ({correct / total:.0%})")
    if misses:
        print("  Misses (top hit != expected):")
        for r in misses:
            got = f"#{r.top_hit.source_id}" if r.top_hit else "none"
            print(
                f"    {r.item.query!r} -> got {got} "
                f"(expected {list(r.item.expected_ids)}, score {r.top_score:.3f})"
            )

    depth = max((len(r.hits) for r in results), default=1)
    if depth > 1:
        found, total_local = recall_at_k(results, depth)
        print(
            f"Recall@{depth} (expected entry anywhere in top {depth}): "
            f"{found}/{total_local} ({found / total_local:.0%})"
        )
        margins = rank_margins(results)
        if margins:
            print("\nTightest top-1 vs top-2 margins (rerank would matter here):")
            for margin, query, runner_up in margins[:5]:
                print(f"  {margin:.3f}  {query!r}")
                print(f"           runner-up: {runner_up!r}")

    print("\nTop-1 score distribution by expected route:")
    for kind in ("local", "fallback", "refuse"):
        print(f"  {kind:9s}: {_score_distribution(results, kind)}")

    taus = np.round(np.arange(0.10, 0.75, 0.05), 2)
    rows = sweep_thresholds(results, taus)
    print("\nThreshold sweep (local-match decision; injection queries excluded):")
    print("   tau   precision   recall     f1")
    for tau, precision, recall, f1 in rows:
        print(f"  {tau:4.2f}    {precision:6.2f}    {recall:6.2f}   {f1:6.2f}")

    best = max(rows, key=lambda row: (row[3], row[0]))
    print(
        f"\nRecommended SIMILARITY_THRESHOLD = {best[0]:.2f} "
        f"(F1={best[3]:.2f}, precision={best[1]:.2f}, recall={best[2]:.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and routing.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help=(
            "Retrieval depth for diagnostics. Deliberately deeper than the "
            "runtime TOP_K: recall@k and rank margins are what justify the "
            "runtime setting."
        ),
    )
    args = parser.parse_args()

    items = load_golden(args.dataset)
    results = evaluate(items, args.top_k)
    report(results)


if __name__ == "__main__":
    main()
