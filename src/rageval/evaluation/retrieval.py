"""Exact retrieval metrics. The definitions are in docs/architecture.md, "Metric semantics"."""

from collections.abc import Sequence
from math import log2

from rageval.contracts import RETRIEVAL_METRICS, Chunk, GoldSpan, MetricScore, RetrievedChunk

NO_GOLD = "no gold evidence"


def _gold_items(gold: Sequence[GoldSpan]) -> dict[int, GoldSpan]:
    """The items that count, by index in `gold`: no duplicates, no whole-document item beside a span."""
    with_spans = {g.document_id for g in gold if g.start is not None}
    return {
        i: g
        for i, g in enumerate(gold)
        if g not in gold[:i] and (g.start is not None or g.document_id not in with_spans)
    }


def _hits(chunk: Chunk, gold: GoldSpan) -> bool:
    if chunk.document_id != gold.document_id:
        return False
    if gold.start is None or gold.end is None:
        return True
    overlap = min(chunk.end, gold.end) - max(chunk.start, gold.start)
    return 2 * overlap >= gold.end - gold.start


def relevant_gold(chunk: Chunk, gold: Sequence[GoldSpan]) -> set[int]:
    """Indexes into `gold` that the chunk hits. Items that do not count (see above) are never returned."""
    return {i for i, g in _gold_items(gold).items() if _hits(chunk, g)}


def score_retrieval(
    retrieved: Sequence[RetrievedChunk], gold: Sequence[GoldSpan], k: int
) -> list[MetricScore]:
    if not gold:
        return [
            MetricScore(name=name, value=None, provider="exact", detail=NO_GOLD) for name in RETRIEVAL_METRICS
        ]

    chunks = [r.chunk for r in retrieved]
    if all(g.start is None for g in gold):
        first_of: dict[str, Chunk] = {}
        for chunk in chunks:
            first_of.setdefault(chunk.document_id, chunk)
        chunks = list(first_of.values())
    chunks = chunks[:k]

    credited: set[int] = set()
    hit_ranks: list[int] = []  # one entry per credited item, in rank order
    for rank, chunk in enumerate(chunks, start=1):
        new = relevant_gold(chunk, gold) - credited
        credited |= new
        hit_ranks += [rank] * len(new)

    total = len(_gold_items(gold))
    positions = [max(rank, j) for j, rank in enumerate(hit_ranks, start=1)]
    dcg = sum(1 / log2(p + 1) for p in positions if p <= k)
    idcg = sum(1 / log2(j + 1) for j in range(1, min(total, k) + 1))
    values = (
        len(credited) / total,
        len(set(hit_ranks)) / len(chunks) if chunks else 0.0,
        1 / hit_ranks[0] if hit_ranks else 0.0,
        dcg / idcg,
    )
    return [
        MetricScore(name=name, value=value, provider="exact")
        for name, value in zip(RETRIEVAL_METRICS, values, strict=True)
    ]
