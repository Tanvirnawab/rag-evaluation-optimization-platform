from collections.abc import Sequence
from statistics import fmean

from rageval.config import Settings
from rageval.contracts import (
    AggregateMetric,
    Answer,
    ExperimentSummary,
    LatencySummary,
    MetricScore,
    QuestionResult,
    StageTimings,
)


def cost_usd(answer: Answer, settings: Settings) -> float:
    if answer.provider == "mock":
        return 0.0
    return (
        answer.prompt_tokens * settings.llm_input_usd_per_1m
        + answer.completion_tokens * settings.llm_output_usd_per_1m
    ) / 1_000_000


def summarize(results: Sequence[QuestionResult]) -> ExperimentSummary:
    outputs = [r.output for r in results if r.output is not None]
    by_metric: dict[str, list[MetricScore]] = {}
    for result in results:
        for score in result.scores:
            by_metric.setdefault(score.name, []).append(score)
    return ExperimentSummary(
        question_count=len(results),
        failed_count=len(results) - len(outputs),
        metrics={name: _aggregate(name, scores) for name, scores in by_metric.items()},
        latency=_latency([o.timings for o in outputs]) if outputs else None,
        cost_usd=sum(r.cost_usd for r in results),
        prompt_tokens=sum(o.answer.prompt_tokens for o in outputs),
        completion_tokens=sum(o.answer.completion_tokens for o in outputs),
    )


def _aggregate(name: str, scores: list[MetricScore]) -> AggregateMetric:
    providers = {s.provider for s in scores}
    if len(providers) > 1:
        raise ValueError(f"{name} mixes score providers: {', '.join(sorted(providers))}")
    values = [s.value for s in scores if s.value is not None]
    return AggregateMetric(mean=fmean(values) if values else None, n=len(values), provider=providers.pop())


def _latency(timings: list[StageTimings]) -> LatencySummary:
    totals = sorted(t.total_ms for t in timings)
    return LatencySummary(
        p50_ms=_percentile(totals, 0.50),
        p95_ms=_percentile(totals, 0.95),
        stage_mean_ms={
            stage: fmean(getattr(t, stage) for t in timings) for stage in StageTimings.model_fields
        },
    )


def _percentile(ordered: list[float], q: float) -> float:
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
