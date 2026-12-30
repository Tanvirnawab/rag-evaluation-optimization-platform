import pytest

from rageval.contracts import (
    AggregateMetric,
    Answer,
    Chunk,
    GoldSpan,
    MetricScore,
    PipelineConfig,
    PipelineOutput,
    Question,
    QuestionResult,
    RetrievedChunk,
    StageTimings,
)
from rageval.diagnostics import rules
from rageval.diagnostics.rules import diagnose
from rageval.evaluation.aggregate import summarize
from rageval.evaluation.retrieval import score_retrieval

GOLD = GoldSpan(document_id="doc", start=1000, end=1100)
GOOD = {"faithfulness": 0.95, "answer_correctness": 0.8, "citation_accuracy": 1.0, "hallucination": 0.0}
OPENAI = {"provider": "openai", "model": "m"}


def config(chunking=None, retrieval=None, generation=None, **top):
    return PipelineConfig(
        chunking=chunking or {}, retrieval=retrieval or {}, generation=generation or OPENAI, **top
    )


def spans(*bounds, document="doc"):
    """One chunk for each (start, end)."""
    return [Chunk(document_id=document, index=i, text="x", start=a, end=b) for i, (a, b) in enumerate(bounds)]


def ranked(hit_rank, top_k=5, size=800):
    """top_k chunks. The one at hit_rank holds GOLD; with None no chunk does."""
    hit = (900, 900 + size)
    return spans(*(hit if rank == hit_rank else (5000, 5000 + size) for rank in range(1, top_k + 1)))


def case(chunks, gold=(GOLD,), scores=None, k=None, providers=None, timings=None, cost=0.0, **answer):
    """One question with its result. Retrieval scores are computed by the real module."""
    retrieved = [RetrievedChunk(rank=i, score=1, chunk=c) for i, c in enumerate(chunks, start=1)]
    values = GOOD | (scores or {})
    providers = {"citation_accuracy": "exact"} | (providers or {})
    judged = [
        MetricScore(name=name, value=value, provider=providers.get(name, "ragas"))
        for name, value in values.items()
    ]
    output = PipelineOutput(
        retrieved=retrieved,
        answer=Answer(text="a", provider="openai", model="m", **({"citations": [1]} | answer)),
        timings=StageTimings(**(timings or {"generate_ms": 100})),
    )
    exact = score_retrieval(retrieved, list(gold), k or max(1, len(chunks)))
    return list(gold), QuestionResult(question_id="", output=output, scores=exact + judged, cost_usd=cost)


FAILED = ([GOLD], QuestionResult(question_id="", error="boom"))


def run(cases, cfg=None):
    """Findings for the cases, which get the IDs q0, q1, ..."""
    questions = [Question(id=f"q{i}", text="t", gold=gold) for i, (gold, _) in enumerate(cases)]
    results = [r.model_copy(update={"question_id": f"q{i}"}) for i, (_, r) in enumerate(cases)]
    return diagnose(cfg or config(), summarize(results), results, questions)


def only(findings, code):
    [finding] = findings
    assert finding.code == code
    return finding


def by_code(findings):
    return {f.code: f for f in findings}


def ids(*numbers):
    return [f"q{n}" for n in numbers]


def changed(finding, cfg=None):
    """The fields that the suggestion changes. Also checks that it is valid and different."""
    cfg = cfg or config()
    new = finding.suggested_config
    assert PipelineConfig.model_validate(new.model_dump()) == new != cfg
    changes = {field: value for field, (_, value) in rules._changes(cfg, new).items()}
    assert all(field in finding.recommendation for field in changes)
    return changes


HIT = case(ranked(1))
MISS = case(ranked(None))


def test_healthy_experiment_has_no_findings():
    assert run([HIT] * 20) == []
    assert run([HIT] * 19 + [MISS]) == []


# --- Failed questions ---


def test_failed_questions():
    finding = only(run([HIT] * 18 + [FAILED] * 2), "failed_questions")
    assert finding.severity == "high"
    [evidence] = finding.evidence
    assert (evidence.metric, evidence.value, evidence.threshold) == ("failed_count", 2, 0)
    assert evidence.question_ids == ids(18, 19)
    assert finding.suggested_config is None
    assert only(run([HIT] * 19 + [FAILED]), "failed_questions").severity == "medium"


def test_all_questions_failed():
    finding = only(run([FAILED] * 12), "failed_questions")
    assert finding.evidence[0].value == 12


# --- Retrieval ---


def test_low_recall():
    finding = only(run([HIT] * 15 + [MISS] * 5), "evidence_not_retrieved")
    assert finding.severity == "high"
    [evidence] = finding.evidence
    assert (evidence.metric, evidence.value, evidence.threshold) == ("recall_at_k", 0.75, 0.8)
    assert evidence.question_ids == ids(15, 16, 17, 18, 19)
    assert changed(finding) == {"retrieval.mode": "hybrid"}


def test_recall_at_the_threshold_is_not_low():
    assert run([HIT] * 16 + [MISS] * 4) == []


@pytest.mark.parametrize(
    ("retrieval", "expected"),
    [
        ({"top_k": 1, "candidate_k": 1}, {"top_k": 5, "candidate_k": 5}),
        ({"top_k": 1}, {"top_k": 5}),
        ({"mode": "hybrid"}, {"rerank": True}),
        ({"mode": "hybrid", "candidate_k": 5}, {"candidate_k": 10}),
        ({"mode": "hybrid", "rerank": True, "candidate_k": 60}, {"candidate_k": 100}),
        ({"mode": "hybrid", "rerank": True, "candidate_k": 100}, {"top_k": 10}),
        ({"mode": "hybrid", "rerank": True, "candidate_k": 100, "top_k": 30}, {"top_k": 50}),
        ({"mode": "hybrid", "rerank": True, "candidate_k": 100, "top_k": 50}, None),
    ],
)
def test_low_recall_suggestion_at_config_limits(retrieval, expected):
    cfg = config(retrieval=retrieval)
    finding = only(run([MISS] * 10, cfg), "evidence_not_retrieved")
    if expected is None:
        assert finding.suggested_config is None
    else:
        assert changed(finding, cfg) == {f"retrieval.{k}": v for k, v in expected.items()}


def test_evidence_ranked_low():
    finding = only(run([case(ranked(1))] * 2 + [case(ranked(4))] * 10), "evidence_ranked_low")
    assert finding.severity == "medium"
    mrr, ndcg = finding.evidence
    assert (mrr.metric, mrr.threshold, mrr.question_ids) == ("mrr", 0.5, ids(*range(2, 12)))
    assert mrr.value == pytest.approx((2 + 10 / 4) / 12)
    assert (ndcg.metric, ndcg.threshold, ndcg.question_ids) == ("ndcg_at_k", 0.6, ids(*range(2, 12)))
    assert changed(finding) == {"retrieval.rerank": True}


def test_evidence_at_rank_two_is_not_low():
    assert run([case(ranked(2))] * 12) == []


def test_low_mrr_caused_by_missing_evidence_is_not_a_ranking_problem():
    assert set(by_code(run([MISS] * 8 + [HIT] * 4))) == {"evidence_not_retrieved"}


def test_ranked_low_with_the_reranker_on():
    cfg = config(retrieval={"rerank": True})
    finding = only(run([case(ranked(5))] * 12, cfg), "evidence_ranked_low")
    assert changed(finding, cfg) == {"retrieval.rerank": False}


def test_irrelevant_context():
    cfg = config(retrieval={"top_k": 10})
    cases = [case(ranked(1, 10))] * 12 + [case(ranked(3, 10))] * 8
    finding = only(run(cases, cfg), "irrelevant_context")
    [evidence] = finding.evidence
    assert (evidence.metric, evidence.threshold) == ("precision_at_k", 0.15)
    assert evidence.value == pytest.approx(0.1)
    assert evidence.question_ids == ids(*range(20))
    assert changed(finding, cfg) == {"retrieval.top_k": 3}
    assert "top 3 of them, recall would be 1.00" in finding.explanation


def test_irrelevant_context_needs_low_precision_and_high_recall():
    assert run([case(ranked(1, 6))] * 12, config(retrieval={"top_k": 6})) == []
    cfg = config(retrieval={"top_k": 10})
    assert run([case(ranked(1, 10))] * 17 + [case(ranked(None, 10))] * 3, cfg) == []


def test_irrelevant_context_without_a_smaller_top_k():
    # The median rank is good enough for MRR, but every fifth question needs the last chunk.
    cfg = config(retrieval={"top_k": 10})
    cases = [case(ranked(1, 10))] * 16 + [case(ranked(10, 10))] * 4
    finding = only(run(cases, cfg), "irrelevant_context")
    assert finding.suggested_config is None


# --- Chunking ---


def test_evidence_cut_by_a_chunk_boundary():
    # The chunk ends 20 characters into the 100 characters of evidence.
    cut = case(spans((220, 1020), (5000, 5800)))
    finding = by_code(run([HIT] * 9 + [cut]))["evidence_cut_by_chunks"]
    assert finding.severity == "medium"
    [evidence] = finding.evidence
    assert (evidence.metric, evidence.value, evidence.threshold) == ("evidence_cut_share", 0.1, 0.1)
    assert evidence.question_ids == ids(9)
    cfg = config(chunking={"chunk_overlap": 50})
    finding = only(run([HIT] * 9 + [cut], cfg), "evidence_cut_by_chunks")
    assert changed(finding, cfg) == {"chunking.chunk_overlap": 100}


def test_rare_cuts_do_not_fire():
    assert run([HIT] * 19 + [case(spans((220, 1020)))]) == []


def test_neighbouring_chunks_that_hold_all_the_evidence_are_not_a_cut():
    assert run([case(spans((260, 1060), (1060, 1860)))] * 12) == []


def test_half_retrieved_evidence_is_a_cut_although_recall_counts_it():
    finding = only(run([case(spans((260, 1060)))] * 12), "evidence_cut_by_chunks")
    assert finding.evidence[0].value == 1


def test_missing_evidence_is_told_apart_from_cut_evidence():
    findings = by_code(run([HIT] * 4 + [MISS] * 4 + [case(spans((220, 1020)))] * 4))
    assert set(findings) == {"evidence_not_retrieved", "evidence_cut_by_chunks"}
    assert findings["evidence_not_retrieved"].evidence[0].question_ids == ids(4, 5, 6, 7)
    assert findings["evidence_cut_by_chunks"].evidence[0].question_ids == ids(8, 9, 10, 11)
    assert findings["evidence_cut_by_chunks"].severity == "high"


@pytest.mark.parametrize(
    ("chunking", "length", "expected"),
    [
        ({"chunk_size": 100, "chunk_overlap": 0}, 300, {"chunk_size": 300}),
        ({"chunk_size": 100, "chunk_overlap": 0}, 210, {"chunk_size": 210}),
        ({"chunk_size": 5000}, 11_000, {"chunk_size": 8000}),
        ({"chunk_size": 8000}, 17_000, {"chunk_overlap": 4000}),
        ({"chunk_size": 8000, "chunk_overlap": 4000}, 17_000, None),
    ],
)
def test_evidence_that_no_chunk_can_hold(chunking, length, expected):
    gold = GoldSpan(document_id="doc", start=0, end=length)
    cfg = config(chunking=chunking)
    finding = only(run([case(ranked(None), gold=[gold])] * 12, cfg), "evidence_cut_by_chunks")
    assert finding.evidence[0].question_ids == ids(*range(12))
    if expected is None:
        assert finding.suggested_config is None
    else:
        assert changed(finding, cfg) == {f"chunking.{k}": v for k, v in expected.items()}


def test_chunks_far_larger_than_the_evidence():
    cfg = config(chunking={"chunk_size": 4000})
    finding = only(run([case(ranked(1, size=2000))] * 12, cfg), "chunks_too_large")
    assert finding.severity == "low"
    [evidence] = finding.evidence
    assert (evidence.metric, evidence.value, evidence.threshold) == ("chunk_to_evidence_ratio", 20, 15)
    assert evidence.question_ids == ids(*range(12))
    assert changed(finding, cfg) == {"chunking.chunk_size": 1000}


def test_chunks_a_bit_larger_than_the_evidence_are_fine():
    assert run([case(ranked(1, size=1400))] * 12, config(chunking={"chunk_size": 4000})) == []


def test_smaller_chunks_reduce_the_overlap_only_when_they_must():
    cfg = config(chunking={"chunk_size": 2000, "chunk_overlap": 1000})
    finding = only(run([case(ranked(1, size=2000))] * 12, cfg), "chunks_too_large")
    assert changed(finding, cfg) == {"chunking.chunk_size": 1000, "chunking.chunk_overlap": 500}


def test_smallest_chunks_get_no_smaller_suggestion():
    gold = GoldSpan(document_id="doc", start=1000, end=1005)
    cfg = config(chunking={"chunk_size": 100, "chunk_overlap": 0})
    finding = only(run([case(ranked(1, size=100 + 100), gold=[gold])] * 12, cfg), "chunks_too_large")
    assert finding.suggested_config is None


# --- Answers ---

LIES = {"faithfulness": 0.2, "hallucination": 0.9}


def test_unsupported_answers_although_the_evidence_was_retrieved():
    cfg = config(generation=OPENAI | {"temperature": 1.0})
    finding = only(run([HIT] * 6 + [case(ranked(1), scores=LIES)] * 6, cfg), "unsupported_answers")
    assert finding.severity == "high"
    faithfulness, hallucination = finding.evidence
    assert (faithfulness.metric, faithfulness.threshold) == ("faithfulness", 0.7)
    assert faithfulness.value == pytest.approx((0.95 + 0.2) / 2)
    assert (hallucination.metric, hallucination.threshold) == ("hallucination", 0.3)
    assert hallucination.value == pytest.approx(0.45)
    assert faithfulness.question_ids == hallucination.question_ids == ids(*range(6, 12))
    assert changed(finding, cfg) == {"generation.temperature": 0}
    assert "heuristic" not in finding.explanation


def test_mostly_faithful_answers_do_not_fire():
    assert run([HIT] * 9 + [case(ranked(1), scores=LIES)] * 3) == []


def test_answers_that_retrieval_broke_are_kept_apart():
    findings = by_code(run([HIT] * 6 + [case(ranked(None), scores=LIES)] * 6))
    assert set(findings) == {"evidence_not_retrieved", "wrong_after_missed_evidence"}
    finding = findings["wrong_after_missed_evidence"]
    assert finding.evidence[0].question_ids == ids(*range(6, 12))
    assert changed(finding) == {"retrieval.mode": "hybrid"}

    both = [case(ranked(1), scores=LIES)] * 6 + [case(ranked(None), scores=LIES)] * 6
    findings = by_code(run(both))
    assert findings["unsupported_answers"].evidence[0].question_ids == ids(*range(6))
    assert findings["wrong_after_missed_evidence"].evidence[0].question_ids == ids(*range(6, 12))


def test_answers_that_a_cut_broke_get_a_chunking_suggestion():
    cut = case(spans((260, 1060)), scores=LIES)
    findings = by_code(run([cut] * 12))
    assert "unsupported_answers" not in findings
    assert changed(findings["wrong_after_missed_evidence"]) == {"chunking.chunk_size": 1600}


def test_wrong_answers_count_only_when_an_llm_judged_them():
    wrong = {"answer_correctness": 0.2}
    finding = only(run([case(ranked(1), scores=wrong)] * 12), "unsupported_answers")
    assert [e.metric for e in finding.evidence] == ["answer_correctness"]
    heuristic = {"answer_correctness": "heuristic"}
    assert run([case(ranked(1), scores=wrong, providers=heuristic)] * 12) == []


def test_mixed_providers_name_only_the_heuristic_scores():
    cases = [case(ranked(1), scores=LIES, providers={"hallucination": "heuristic"})] * 12
    finding = only(run(cases), "unsupported_answers")
    assert finding.explanation.endswith("heuristic, not LLM-judged: hallucination.")


def test_mock_answers_get_no_generation_setting_to_change():
    cfg = config(generation={"provider": "mock", "temperature": 1.0})
    finding = only(run([case(ranked(1), scores=LIES)] * 12, cfg), "unsupported_answers")
    assert finding.suggested_config is None
    assert "mock" in finding.recommendation


def test_without_gold_only_the_answer_rules_can_fire():
    assert run([case(ranked(1), gold=[], scores={"citation_accuracy": None})] * 12) == []
    lies = LIES | {"citation_accuracy": None}
    finding = only(run([case(ranked(1), gold=[], scores=lies)] * 12), "unsupported_answers")
    assert finding.title == "Answers are wrong or unsupported"
    assert "Bad answers without gold evidence: 12" in finding.explanation
    assert "All the evidence" not in finding.explanation


def test_bad_citations():
    cases = [HIT] * 5
    cases += [case(ranked(1), scores={"citation_accuracy": 0.0}, citations=c) for c in [[]] * 3 + [[9]] * 4]
    cfg = config(generation=OPENAI | {"temperature": 0.5})
    finding = only(run(cases, cfg), "bad_citations")
    [evidence] = finding.evidence
    assert (evidence.metric, evidence.threshold) == ("citation_accuracy", 0.5)
    assert evidence.value == pytest.approx(5 / 12)
    assert evidence.question_ids == ids(*range(5, 12))
    assert "Citing nothing: 3." in finding.explanation
    assert "a number that no chunk has: 4." in finding.explanation
    assert changed(finding, cfg) == {"generation.temperature": 0}


def test_citations_at_the_threshold_or_after_failed_retrieval_do_not_fire():
    bad = {"citation_accuracy": 0.0}
    assert run([HIT] * 6 + [case(ranked(1), scores=bad)] * 6) == []
    assert "bad_citations" not in by_code(run([case(ranked(None), scores=bad)] * 12))


# --- Latency and cost ---


def slow(stage, ms=3000, **kwargs):
    return case(ranked(1), timings={"embed_ms": 10, "search_ms": 10} | {stage: ms}, **kwargs)


@pytest.mark.parametrize(
    ("stage", "title", "cfg", "expected"),
    [
        ("rerank_ms", "Reranking", {"retrieval": {"rerank": True}}, {"retrieval.candidate_k": 10}),
        (
            "rerank_ms",
            "Reranking",
            {"retrieval": {"rerank": True, "candidate_k": 7}},
            {"retrieval.candidate_k": 5},
        ),
        (
            "rerank_ms",
            "Reranking",
            {"retrieval": {"rerank": True, "candidate_k": 5}},
            {"retrieval.rerank": False},
        ),
        ("search_ms", "Vector search", {"retrieval": {"mode": "hybrid"}}, {"retrieval.mode": "dense"}),
        ("search_ms", "Vector search", {}, None),
        (
            "embed_ms",
            "Embedding the question",
            {},
            {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
        ),
        (
            "embed_ms",
            "Embedding the question",
            {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
            None,
        ),
        ("generate_ms", "Answer generation", {}, None),
    ],
)
def test_slow_stage(stage, title, cfg, expected):
    cfg = config(**cfg)
    finding = only(run([slow(stage)] * 11 + [HIT], cfg), "slow_stage")
    assert finding.title == f"{title} dominates the latency"
    p50, mean = finding.evidence
    assert (p50.metric, p50.value, p50.threshold) == (
        "latency_p50_ms",
        pytest.approx(3000 + 10 * (2 if stage in ("rerank_ms", "generate_ms") else 1)),
        2000,
    )
    assert mean.metric == stage and mean.value > mean.threshold
    assert p50.question_ids == ids(*range(11))
    if expected is None:
        assert finding.suggested_config is None
    else:
        assert changed(finding, cfg) == expected


def test_long_answers_get_a_lower_token_limit():
    cases = [slow("generate_ms", completion_tokens=400)] * 12
    assert changed(only(run(cases), "slow_stage")) == {"generation.max_tokens": 256}
    cfg = config(generation=OPENAI | {"max_tokens": 16})
    assert only(run(cases, cfg), "slow_stage").suggested_config is None


def test_fast_or_balanced_latency_does_not_fire():
    assert run([slow("rerank_ms", 1900)] * 12, config(retrieval={"rerank": True})) == []
    balanced = case(ranked(1), timings={"rerank_ms": 1500, "generate_ms": 1500})
    assert run([balanced] * 12, config(retrieval={"rerank": True})) == []


def costly(prompt=3000, completion=100, cost=0.01, hit=2):
    return case(ranked(hit), cost=cost, prompt_tokens=prompt, completion_tokens=completion)


def test_prompt_drives_cost():
    finding = only(run([costly()] * 11 + [costly(prompt=100)]), "prompt_drives_cost")
    cost, tokens = finding.evidence
    assert (cost.metric, cost.value, cost.threshold) == ("cost_usd", pytest.approx(0.12), None)
    assert (tokens.metric, tokens.value, tokens.threshold) == ("prompt_tokens", 33_100, 24_000)
    assert tokens.question_ids == ids(*range(11))
    assert changed(finding) == {"retrieval.top_k": 2}


def test_cost_near_misses():
    assert run([costly(cost=0)] * 12) == []
    assert run([costly(prompt=1400, completion=10)] * 12) == []
    assert run([costly(completion=200)] * 12) == []


def test_prompt_cost_with_the_smallest_top_k_and_chunks():
    cfg = config(retrieval={"top_k": 1})
    cases = [case(ranked(1, 1), cost=0.01, prompt_tokens=3000, completion_tokens=10)] * 12
    assert changed(only(run(cases, cfg), "prompt_drives_cost"), cfg) == {"chunking.chunk_size": 400}
    cfg = config(retrieval={"top_k": 1}, chunking={"chunk_size": 100, "chunk_overlap": 0})
    assert only(run(cases, cfg), "prompt_drives_cost").suggested_config is None


# --- All findings together ---


def test_order_is_by_severity():
    lies = case(ranked(5), scores=LIES, timings={"rerank_ms": 5000}, cost=0.1, prompt_tokens=9000)
    findings = run([lies] * 18 + [FAILED] * 2, config(retrieval={"rerank": True}))
    assert [(f.severity, f.code) for f in findings] == [
        ("high", "failed_questions"),
        ("high", "unsupported_answers"),
        ("medium", "evidence_ranked_low"),
        ("medium", "slow_stage"),
        ("low", "prompt_drives_cost"),
    ]


def test_opposite_suggestions_for_one_field_are_not_both_made():
    cfg = config(retrieval={"mode": "hybrid", "rerank": True})
    findings = run([case(ranked(None), timings={"rerank_ms": 5000})] * 12, cfg)
    recall, latency = findings
    assert changed(recall, cfg) == {"retrieval.candidate_k": 40}
    assert latency.code == "slow_stage" and latency.suggested_config is None
    assert "opposite change of retrieval.candidate_k" in latency.recommendation
    assert "Run an experiment" not in latency.recommendation


def test_small_samples_give_hints_only():
    finding = only(run([HIT] * 5 + [MISS] * 4), "evidence_not_retrieved")
    assert finding.severity == "low"
    assert "Only 9 questions measured, so this is a hint" in finding.explanation
    assert only(run([HIT] * 6 + [MISS] * 4), "evidence_not_retrieved").severity == "high"


def test_metrics_without_a_value_are_skipped():
    empty = dict.fromkeys(GOOD)
    cases = [case(ranked(1), gold=[], scores=empty)] * 12
    assert run(cases) == []
    assert summarize([cases[0][1]]).metrics["mrr"] == AggregateMetric(mean=None, n=0, provider="exact")


def test_no_results():
    assert run([]) == []
