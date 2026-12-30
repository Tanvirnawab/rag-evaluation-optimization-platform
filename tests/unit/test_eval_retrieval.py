"""Expected values are worked out by hand from the definitions in docs/architecture.md.

Discounts used below, 1 / log2(rank + 1): rank 1 = 1, 2 = 0.6309, 3 = 0.5, 4 = 0.4307, 5 = 0.3869.
"""

import random
from math import log2

import pytest

from rageval.contracts import Chunk, GoldSpan, RetrievedChunk
from rageval.evaluation.retrieval import relevant_gold, score_retrieval


def chunk(document_id: str, start: int = 0, end: int = 100) -> Chunk:
    return Chunk(document_id=document_id, index=0, text="x" * (end - start), start=start, end=end)


def ranked(*chunks: Chunk) -> list[RetrievedChunk]:
    return [RetrievedChunk(rank=i, score=1 / i, chunk=c) for i, c in enumerate(chunks, start=1)]


def span(document_id: str, start: int, end: int) -> GoldSpan:
    return GoldSpan(document_id=document_id, start=start, end=end)


def values(retrieved, gold, k) -> list[float | None]:
    """[recall, precision, mrr, ndcg]"""
    scores = score_retrieval(retrieved, gold, k)
    assert [s.name for s in scores] == ["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"]
    assert {s.provider for s in scores} == {"exact"}
    return [s.value for s in scores]


A, B, C = span("a", 0, 100), span("b", 0, 100), span("c", 0, 100)
MISS = chunk("other")


def test_worked_example_from_the_architecture_document():
    # Rank 2 repeats A. Recall 2/3, precision 2/5, NDCG (1 + 0.4307) / (1 + 0.6309 + 0.5).
    retrieved = ranked(chunk("a"), chunk("a"), MISS, chunk("b"), MISS)
    assert values(retrieved, [A, B, C], 5) == pytest.approx([0.6667, 0.4, 1.0, 0.6714], abs=1e-4)


def test_one_chunk_hitting_every_span_is_perfect_ndcg():
    # Positions become 1, 2, 3, the ideal ones. One useful chunk out of two.
    gold = [span("a", 0, 10), span("a", 20, 30), span("a", 40, 50)]
    assert values(ranked(chunk("a"), MISS), gold, 5) == [1.0, 0.5, 1.0, 1.0]


def test_one_chunk_hitting_several_spans_below_rank_one():
    # Rank 2 hits both spans: positions 2 and 2. NDCG (0.6309 + 0.6309) / (1 + 0.6309) = 0.7737.
    gold = [span("a", 0, 10), span("a", 20, 30)]
    assert values(ranked(MISS, chunk("a")), gold, 5) == pytest.approx([1.0, 0.5, 0.5, 0.7737], abs=1e-4)


def test_items_pushed_past_k_earn_no_gain():
    # k = 2, rank 2 hits three spans: positions 2, 2, 3 and the last is cut. 1.2619 / 1.6309 = 0.7737.
    gold = [span("a", 0, 10), span("a", 20, 30), span("a", 40, 50)]
    assert values(ranked(MISS, chunk("a")), gold, 2) == pytest.approx([1.0, 0.5, 0.5, 0.7737], abs=1e-4)


def test_perfect_retrieval():
    assert values(ranked(chunk("a"), chunk("b"), chunk("c")), [A, B, C], 3) == [1.0, 1.0, 1.0, 1.0]


def test_small_k_with_more_gold_than_k():
    # k = 2 finds two of three: recall 2/3, but the ranking itself could not be better.
    retrieved = ranked(chunk("a"), chunk("b"), chunk("c"))
    assert values(retrieved, [A, B, C], 2) == pytest.approx([0.6667, 1.0, 1.0, 1.0], abs=1e-4)


def test_first_hit_at_rank_three():
    # Recall 1/1, precision 1/3, MRR 1/3, NDCG 0.5 / 1.
    assert values(ranked(MISS, MISS, chunk("a")), [A], 5) == pytest.approx(
        [1.0, 0.3333, 0.3333, 0.5], abs=1e-4
    )


def test_nothing_retrieved_and_nothing_relevant_are_zero():
    assert values([], [A], 5) == [0.0, 0.0, 0.0, 0.0]
    assert values(ranked(MISS), [A], 5) == [0.0, 0.0, 0.0, 0.0]


def test_a_hit_below_k_does_not_count():
    assert values(ranked(MISS, MISS, chunk("a")), [A], 2) == [0.0, 0.0, 0.0, 0.0]


def test_no_gold_gives_none_with_a_reason():
    scores = score_retrieval(ranked(chunk("a")), [], 5)
    assert [(s.value, s.detail) for s in scores] == [(None, "no gold evidence")] * 4


def test_overlap_boundary():
    gold = [span("a", 100, 200)]
    assert relevant_gold(chunk("a", 0, 150), gold) == {0}  # 50 of 100
    assert relevant_gold(chunk("a", 0, 149), gold) == set()  # 49 of 100
    assert relevant_gold(chunk("a", 150, 400), gold) == {0}
    assert relevant_gold(chunk("a", 151, 400), gold) == set()
    assert relevant_gold(chunk("a", 120, 170), gold) == {0}  # inside the span
    assert relevant_gold(chunk("a", 300, 400), gold) == set()  # negative overlap
    assert relevant_gold(chunk("b", 100, 200), gold) == set()
    odd = [span("a", 0, 5)]
    assert relevant_gold(chunk("a", 0, 3), odd) == {0}  # 3 of 5
    assert relevant_gold(chunk("a", 0, 2), odd) == set()  # 2 of 5


def test_document_level_gold_counts_each_document_once():
    # Documents in order: a, other, b. Recall 2/2, precision 2/3, NDCG (1 + 0.5) / (1 + 0.6309) = 0.9197.
    retrieved = ranked(chunk("a"), chunk("a", 100, 200), MISS, chunk("a", 200, 300), chunk("b"))
    gold = [GoldSpan(document_id="a"), GoldSpan(document_id="b")]
    assert values(retrieved, gold, 5) == pytest.approx([1.0, 0.6667, 1.0, 0.9197], abs=1e-4)


def test_document_level_ranking_is_deduplicated_before_the_cut():
    # b is the fifth chunk but the second document, so k = 2 reaches it.
    retrieved = ranked(*[chunk("a", i * 100, i * 100 + 100) for i in range(4)], chunk("b"))
    gold = [GoldSpan(document_id="a"), GoldSpan(document_id="b")]
    assert values(retrieved, gold, 2) == [1.0, 1.0, 1.0, 1.0]


def test_mixed_gold():
    # Document a has a span, so its whole-document item is dropped: G = 2 (span in a, document b).
    # Chunks are ranked as retrieved. Rank 1 misses the span, 2 hits it, 3 hits b, 4 repeats b.
    # Recall 2/2, precision 2/4, MRR 1/2, NDCG (0.6309 + 0.5) / 1.6309 = 0.6934.
    gold = [GoldSpan(document_id="a"), span("a", 500, 600), GoldSpan(document_id="b")]
    retrieved = ranked(chunk("a", 0, 100), chunk("a", 500, 600), chunk("b"), chunk("b", 100, 200))
    assert values(retrieved, gold, 5) == pytest.approx([1.0, 0.5, 0.5, 0.6934], abs=1e-4)
    assert relevant_gold(retrieved[0].chunk, gold) == set()
    assert relevant_gold(retrieved[1].chunk, gold) == {1}


def test_duplicate_gold_is_counted_once():
    assert values(ranked(chunk("a")), [A, A], 5) == [1.0, 1.0, 1.0, 1.0]
    assert values(ranked(chunk("a")), [GoldSpan(document_id="a")] * 3, 5) == [1.0, 1.0, 1.0, 1.0]


def test_random_inputs_stay_in_range():
    rng = random.Random(7)
    for _ in range(2000):
        chunks = []
        for _ in range(rng.randint(0, 12)):
            start = rng.randint(0, 80)
            chunks.append(chunk(rng.choice("abc"), start, start + rng.randint(1, 60)))
        gold = []
        for _ in range(rng.randint(1, 8)):
            start = rng.randint(0, 100)
            whole = rng.random() < 0.3
            document_id = rng.choice("abcd")
            gold.append(
                GoldSpan(document_id=document_id)
                if whole
                else span(document_id, start, start + rng.randint(1, 40))
            )
        assert all(0 <= v <= 1 for v in values(ranked(*chunks), gold, rng.randint(1, 12)))


def plain_binary_ndcg(documents: list[str], relevant: set[str], k: int) -> float:
    gains = [1 if d in relevant else 0 for d in documents[:k]]
    ideal = sorted([1] * len(relevant) + [0] * k, reverse=True)[:k]

    def dcg(gains: list[int]) -> float:
        return sum(g / log2(i + 2) for i, g in enumerate(gains))

    return dcg(gains) / dcg(ideal)


def test_document_level_ndcg_equals_plain_binary_ndcg():
    rng = random.Random(11)
    for _ in range(1000):
        chunks = [chunk(rng.choice("abcdefgh")) for _ in range(rng.randint(0, 20))]
        relevant = set(rng.sample("abcdefghij", rng.randint(1, 6)))
        k = rng.randint(1, 10)
        documents = []
        for c in chunks:
            if c.document_id not in documents:
                documents.append(c.document_id)
        got = values(ranked(*chunks), [GoldSpan(document_id=d) for d in sorted(relevant)], k)[3]
        assert got == pytest.approx(plain_binary_ndcg(documents, relevant, k), abs=1e-12)
