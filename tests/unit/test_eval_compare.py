from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from rageval.contracts import (
    GENERATION_METRICS,
    RETRIEVAL_METRICS,
    AggregateMetric,
    ExperimentOut,
    ExperimentSummary,
    GenerationConfig,
    LatencySummary,
    MetricComparison,
    PipelineConfig,
    RetrievalConfig,
)
from rageval.evaluation.compare import compare

DATASET = UUID(int=1)
RUN_METRICS = ("latency_p50_ms", "latency_p95_ms", "cost_usd")


def experiment(
    value: float = 0.5,
    *,
    provider: str = "heuristic",
    n: int = 10,
    generation: str = "openai",
    top_k: int = 5,
    summary: dict | None = None,
    has_summary: bool = True,
    **fields,
) -> ExperimentOut:
    config = PipelineConfig(
        generation=GenerationConfig(provider=generation), retrieval=RetrievalConfig(top_k=top_k)
    )
    metrics = {name: AggregateMetric(mean=value, n=n, provider="exact") for name in RETRIEVAL_METRICS}
    metrics |= {name: AggregateMetric(mean=value, n=n, provider=provider) for name in GENERATION_METRICS}
    summary_fields = {
        "question_count": 10,
        "failed_count": 0,
        "metrics": metrics,
        "latency": LatencySummary(p50_ms=100, p95_ms=200, stage_mean_ms={}),
        "cost_usd": 0.01,
        "prompt_tokens": 1000,
        "completion_tokens": 100,
    } | (summary or {})
    now = datetime(2026, 1, 1, tzinfo=UTC)
    defaults = {
        "id": uuid4(),
        "name": "e",
        "dataset_id": DATASET,
        "dataset_name": "d",
        "dataset_version": 1,
        "question_set_hash": "q",
        "pipeline_id": None,
        "pipeline_name": "p",
        "config": config,
        "config_hash": config.config_hash(),
        "status": "completed",
        "progress_done": 10,
        "progress_total": 10,
        "error": None,
        "summary": ExperimentSummary(**summary_fields) if has_summary else None,
        "created_at": now,
        "started_at": now,
        "finished_at": now,
    }
    return ExperimentOut(**(defaults | fields))


def rows(*experiments: ExperimentOut) -> dict[str, MetricComparison]:
    return {row.metric: row for row in compare(list(experiments)).metrics}


def blocked(*experiments: ExperimentOut) -> set[str]:
    """Metrics that are not comparable. Each must give a reason and name no winner."""
    result = {name: row for name, row in rows(*experiments).items() if not row.comparable}
    assert all(row.reason and row.best == [] for row in result.values())
    return set(result)


ALL = {*RETRIEVAL_METRICS, *GENERATION_METRICS, *RUN_METRICS}


def test_rows_order_values_and_winner():
    a, b = experiment(0.5), experiment(0.7)
    result = compare([a, b])
    assert result.experiments == [a, b]
    assert [row.metric for row in result.metrics] == [
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "citation_accuracy",
        "hallucination",
        "latency_p50_ms",
        "latency_p95_ms",
        "cost_usd",
    ]
    mrr = rows(a, b)["mrr"]
    assert mrr.values == {a.id: 0.5, b.id: 0.7}
    assert mrr.providers == {a.id: "exact", b.id: "exact"}
    assert (mrr.best, mrr.comparable, mrr.reason, mrr.lower_is_better) == ([b.id], True, None, False)


def test_lower_is_better():
    a = experiment(0.5, summary={"cost_usd": 0.02})
    b = experiment(0.7, summary={"latency": LatencySummary(p50_ms=90, p95_ms=300, stage_mean_ms={})})
    result = rows(a, b)
    assert result["hallucination"].best == [a.id]
    assert result["latency_p50_ms"].best == [b.id]
    assert result["latency_p95_ms"].best == [a.id]
    assert result["cost_usd"].best == [b.id]
    assert {name for name, row in result.items() if row.lower_is_better} == {"hallucination", *RUN_METRICS}


def test_ties_within_tolerance():
    a, b, c = experiment(0.3), experiment(0.1 + 0.2), experiment(0.2)
    assert rows(a, b, c)["mrr"].best == [a.id, b.id]
    d = experiment(0.3 + 1e-8)
    assert rows(a, d)["mrr"].best == [d.id]


@pytest.mark.parametrize(
    "other", [{"dataset_id": UUID(int=2)}, {"dataset_version": 2}, {"question_set_hash": "other"}]
)
def test_guard_1_different_data(other):
    # The odd one out is last, so every pair must be checked, not only the first two.
    assert blocked(experiment(), experiment(), experiment(**other)) == ALL


def test_guard_2_missing_values():
    assert blocked(experiment(), experiment(has_summary=False, status="failed")) == ALL
    no_latency = experiment(summary={"latency": None})
    assert blocked(experiment(), no_latency) == {"latency_p50_ms", "latency_p95_ms"}
    unscored = experiment(
        summary={"metrics": {"mrr": AggregateMetric(mean=None, n=0, provider="exact")}},
    )
    result = rows(experiment(), unscored)
    assert blocked(experiment(), unscored) == {*RETRIEVAL_METRICS, *GENERATION_METRICS}
    assert result["mrr"].values[unscored.id] is None


def test_guard_3_different_score_providers():
    assert blocked(experiment(), experiment(provider="ragas")) == set(GENERATION_METRICS)


def test_guard_4_different_number_of_questions():
    assert blocked(experiment(), experiment(n=9)) == {*RETRIEVAL_METRICS, *GENERATION_METRICS}
    assert blocked(experiment(), experiment(summary={"failed_count": 1})) == set(RUN_METRICS)


def test_guard_5_different_generation_providers():
    mock = experiment(generation="mock", summary={"cost_usd": 0, "prompt_tokens": 0, "completion_tokens": 0})
    assert blocked(experiment(), mock) == set(RUN_METRICS)
    assert blocked(mock, mock.model_copy(update={"id": uuid4()})) == set()


def test_guard_6_prices_not_configured():
    free = experiment(summary={"cost_usd": 0})
    assert blocked(experiment(), free) == {"cost_usd"}
    assert "price" in rows(experiment(), free)["cost_usd"].reason
    no_tokens = experiment(summary={"cost_usd": 0, "prompt_tokens": 0, "completion_tokens": 0})
    assert blocked(experiment(), no_tokens) == set()


def test_different_k_is_a_note_on_retrieval_rows_only():
    a, b = experiment(0.5), experiment(0.7, top_k=10)
    result = rows(a, b)
    assert {name for name, row in result.items() if row.reason == "k differs"} == set(RETRIEVAL_METRICS)
    assert all(row.comparable for row in result.values())
    assert result["recall_at_k"].best == [b.id]


def test_guard_7_models_with_other_prices():
    def config(model: str) -> PipelineConfig:
        return PipelineConfig(generation=GenerationConfig(provider="openai", model=model))

    a, b = experiment(config=config("small")), experiment(config=config("large"))
    assert blocked(a, b) == {"cost_usd"}
    assert blocked(a, experiment(config=config("small"))) == set()
