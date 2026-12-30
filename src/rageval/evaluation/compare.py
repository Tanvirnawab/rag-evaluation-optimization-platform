"""Side-by-side comparison. The guards are numbered as in docs/architecture.md."""

from collections.abc import Iterable
from uuid import UUID

from rageval.contracts import (
    GENERATION_METRICS,
    LOWER_IS_BETTER,
    RETRIEVAL_METRICS,
    ComparisonOut,
    ExperimentOut,
    ExperimentSummary,
    MetricComparison,
    ScoreProvider,
)

_LATENCY = ("latency_p50_ms", "latency_p95_ms")
_RUN_METRICS = (*_LATENCY, "cost_usd")
_TIE = 1e-9


def compare(experiments: list[ExperimentOut]) -> ComparisonOut:
    names = (*RETRIEVAL_METRICS, *GENERATION_METRICS, *_RUN_METRICS)
    return ComparisonOut(experiments=experiments, metrics=[_row(name, experiments) for name in names])


def _row(metric: str, experiments: list[ExperimentOut]) -> MetricComparison:
    values: dict[UUID, float | None] = {}
    providers: dict[UUID, ScoreProvider | None] = {}
    counts: set[int] = set()
    for e in experiments:
        values[e.id], providers[e.id], n = _read(metric, e.summary)
        counts.add(n)

    lower = metric in LOWER_IS_BETTER
    reason = _blocker(metric, experiments, values, providers, counts)
    best: list[UUID] = []
    comparable = reason is None
    if comparable:
        present = {i: v for i, v in values.items() if v is not None}
        target = min(present.values()) if lower else max(present.values())
        best = [i for i, v in present.items() if abs(v - target) <= _TIE]
        if metric in RETRIEVAL_METRICS and _differ(e.config.retrieval.top_k for e in experiments):
            reason = "k differs"
    return MetricComparison(
        metric=metric,
        lower_is_better=lower,
        values=values,
        providers=providers,
        best=best,
        comparable=comparable,
        reason=reason,
    )


def _read(metric: str, summary: ExperimentSummary | None) -> tuple[float | None, ScoreProvider | None, int]:
    """Value, provider and the number of questions behind the value."""
    if metric in _RUN_METRICS:
        if summary is None:
            return None, "exact", 0
        succeeded = summary.question_count - summary.failed_count
        if metric == "cost_usd":
            return summary.cost_usd, "exact", succeeded
        if summary.latency is None:
            return None, "exact", succeeded
        p50 = metric == "latency_p50_ms"
        return summary.latency.p50_ms if p50 else summary.latency.p95_ms, "exact", succeeded
    score = summary.metrics.get(metric) if summary else None
    return (score.mean, score.provider, score.n) if score else (None, None, 0)


def _blocker(
    metric: str,
    experiments: list[ExperimentOut],
    values: dict[UUID, float | None],
    providers: dict[UUID, ScoreProvider | None],
    counts: set[int],
) -> str | None:
    """The first guard that fails, or None when the row is comparable."""
    # 1
    if _differ(e.dataset_id for e in experiments):
        return "datasets differ"
    if _differ(e.dataset_version for e in experiments):
        return "dataset versions differ"
    if _differ(e.question_set_hash for e in experiments):
        return "question sets differ"
    # 2
    if None in values.values():
        return "a value is missing"
    # 3
    if _differ(providers.values()):
        return "score providers differ"
    # 4
    if len(counts) > 1:
        return f"number of scored questions differs: {', '.join(map(str, sorted(counts)))}"
    # 5
    if metric in _RUN_METRICS and _differ(e.config.generation.provider for e in experiments):
        return "generation providers differ"
    # 6
    if metric == "cost_usd" and any(_unpriced(e) for e in experiments):
        return "prices are not configured: an LLM run used tokens but cost 0"
    # 7
    if metric == "cost_usd" and _differ(e.config.generation.model for e in experiments):
        return "models differ, but prices are configured for one model only"
    return None


def _unpriced(experiment: ExperimentOut) -> bool:
    summary = experiment.summary
    return (
        experiment.config.generation.provider == "openai"
        and summary is not None
        and summary.cost_usd == 0
        and summary.prompt_tokens + summary.completion_tokens > 0
    )


def _differ(items: Iterable[object]) -> bool:
    return len(set(items)) > 1
