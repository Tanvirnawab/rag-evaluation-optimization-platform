import pytest

from rageval.config import Settings
from rageval.contracts import Answer, MetricScore, PipelineOutput, QuestionResult, StageTimings
from rageval.evaluation.aggregate import cost_usd, summarize


def result(
    question_id: str, *scores: MetricScore, search_ms: float = 0, generate_ms: float = 0, cost: float = 0
) -> QuestionResult:
    answer = Answer(text="x", provider="openai", model="m", prompt_tokens=10, completion_tokens=3)
    timings = StageTimings(search_ms=search_ms, generate_ms=generate_ms)
    output = PipelineOutput(retrieved=[], answer=answer, timings=timings)
    return QuestionResult(question_id=question_id, output=output, scores=list(scores), cost_usd=cost)


def score(name: str, value: float | None, provider: str = "exact") -> MetricScore:
    return MetricScore(name=name, value=value, provider=provider)


def test_means_skip_missing_values_and_failed_questions():
    summary = summarize(
        [
            result("1", score("mrr", 1.0), score("faithfulness", None, "ragas")),
            result("2", score("mrr", 0.5), score("faithfulness", None, "ragas")),
            result("3", score("mrr", None), score("faithfulness", None, "ragas")),
            QuestionResult(question_id="4", error="boom"),
        ]
    )
    assert (summary.question_count, summary.failed_count) == (4, 1)
    assert summary.metrics["mrr"].mean == 0.75  # (1 + 0.5) / 2
    assert summary.metrics["mrr"].n == 2
    assert summary.metrics["faithfulness"].model_dump() == {"mean": None, "n": 0, "provider": "ragas"}
    assert (summary.prompt_tokens, summary.completion_tokens) == (30, 9)


def test_two_providers_for_one_metric_are_refused():
    with pytest.raises(ValueError, match="faithfulness"):
        summarize(
            [
                result("1", score("faithfulness", 1, "ragas")),
                result("2", score("faithfulness", 1, "heuristic")),
            ]
        )


def test_latency_percentiles_interpolate():
    # Totals 10, 20, 30, 40. p50 at position 1.5 = 25. p95 at position 2.85 = 30 + 0.85 * 10 = 38.5.
    summary = summarize(
        [
            result("1", search_ms=10, generate_ms=30),
            result("2", search_ms=10),
            result("3", search_ms=20, generate_ms=10),
            result("4", search_ms=20),
            QuestionResult(question_id="5", error="boom"),
        ]
    )
    assert summary.latency.p50_ms == pytest.approx(25)
    assert summary.latency.p95_ms == pytest.approx(38.5)
    assert summary.latency.stage_mean_ms == {
        "embed_ms": 0,
        "search_ms": 15,
        "rerank_ms": 0,
        "generate_ms": 10,
    }


def test_latency_of_one_question():
    latency = summarize([result("1", search_ms=7)]).latency
    assert (latency.p50_ms, latency.p95_ms) == (7, 7)


def test_nothing_succeeded():
    for results in ([], [QuestionResult(question_id="1", error="boom")]):
        summary = summarize(results)
        assert summary.latency is None
        assert summary.metrics == {}
        assert summary.cost_usd == 0


def test_cost():
    settings = Settings(_env_file=None, llm_input_usd_per_1m=0.15, llm_output_usd_per_1m=0.6)
    tokens = {"model": "m", "text": "x", "prompt_tokens": 2000, "completion_tokens": 500}
    # 2000 * 0.15 / 1e6 + 500 * 0.6 / 1e6 = 0.0003 + 0.0003
    assert cost_usd(Answer(provider="openai", **tokens), settings) == pytest.approx(0.0006)
    assert cost_usd(Answer(provider="mock", **tokens), settings) == 0


def test_summary_cost_is_the_sum():
    assert summarize([result("1", cost=0.25), result("2", cost=0.5)]).cost_usd == 0.75
