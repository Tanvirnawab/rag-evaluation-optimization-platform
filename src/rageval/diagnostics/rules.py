"""Rules that turn one experiment's stored scores into findings.

A finding states what was measured. Its recommendation is an experiment to run, never a promised gain.
"""

from bisect import bisect_left
from collections.abc import Callable, Sequence, Sized
from dataclasses import dataclass
from functools import cached_property
from statistics import fmean, median
from typing import Any

from rageval.contracts import (
    Evidence,
    ExperimentSummary,
    Finding,
    GoldSpan,
    PipelineConfig,
    PipelineOutput,
    Question,
    QuestionResult,
    Severity,
)
from rageval.evaluation.retrieval import relevant_gold, score_retrieval

MIN_SAMPLE = 10  # With fewer questions, one of them moves a mean by over 0.1, so findings are only hints.
AFFECTED_SHARE = 0.1  # Below one question in ten, read those questions instead of changing the pipeline.

LOW_RECALL = 0.8  # A fifth of the evidence is missing, and no later stage can bring it back.
HIGH_RECALL = 0.9  # Only a pipeline that finds nearly everything can afford to retrieve less.
LOW_MRR = 0.5  # The first evidence sits at rank 2 on average.
LOW_NDCG = 0.6  # A single piece of evidence scores 0.63 at rank 2 and 0.5 at rank 3.
LOW_PRECISION = 0.15  # One evidence chunk among the default 5 scores 0.2, so that must not count as low.

WHOLE_SPAN = 0.9  # Chunks lose whitespace at their edges, so a complete span can be a little short.
LARGE_CHUNK_RATIO = 15  # One quoted sentence in a default chunk of 800 characters gives about 10.

LOW_FAITHFULNESS = 0.7  # Nearly a third of the answer has no support in the retrieved text.
HIGH_HALLUCINATION = 0.3  # The same share, for the metric that counts the unsupported part.
LOW_CORRECTNESS = 0.5  # The answer is more wrong than right.
LOW_CITATION_ACCURACY = 0.5  # Most cited passages do not hold the evidence.

SLOW_P50_MS = 2000  # A faster answer feels interactive, whichever stage takes most of the time.
DOMINANT_STAGE_SHARE = 0.6  # One stage takes clearly longer than all the others together.
PROMPT_RATIO = 20  # Output tokens usually cost 3 to 5 times more; at 20 to 1 the prompt is most of the bill.
LONG_PROMPT_TOKENS = 1500  # The default 5 chunks of 800 characters are about 1,100 tokens.

# Limits of the config fields in contracts.py.
MIN_CHUNK_SIZE, MAX_CHUNK_SIZE = 100, 8000
MAX_TOP_K, MAX_CANDIDATE_K = 50, 100
MIN_MAX_TOKENS = 16
DEFAULT_TOP_K = 5

_SEVERITIES: tuple[Severity, ...] = ("high", "medium", "low")
_STAGES = {
    "embed_ms": "Embedding the question",
    "search_ms": "Vector search",
    "rerank_ms": "Reranking",
    "generate_ms": "Answer generation",
}


@dataclass(frozen=True)
class _Row:
    """One question that produced an output."""

    id: str
    gold: list[GoldSpan]
    output: PipelineOutput
    scores: dict[str, float]  # only metrics that have a value

    @property
    def spans(self) -> list[GoldSpan]:
        return [g for g in self.gold if g.start is not None]

    def missed(self) -> list[GoldSpan]:
        return [g for g in self.gold if not any(relevant_gold(r.chunk, [g]) for r in self.output.retrieved)]


@dataclass(frozen=True)
class _Run:
    config: PipelineConfig
    summary: ExperimentSummary
    rows: list[_Row]
    failed_ids: list[str]

    def mean(self, metric: str) -> float | None:
        aggregate = self.summary.metrics.get(metric)
        return aggregate.mean if aggregate else None

    def scored(self, metric: str) -> int:
        return self.summary.metrics[metric].n

    def heuristic(self, metric: str) -> bool:
        aggregate = self.summary.metrics.get(metric)
        return aggregate is not None and aggregate.provider == "heuristic"

    @cached_property
    def cut(self) -> dict[str, list[GoldSpan]]:
        """Evidence that a chunk boundary cut, by question."""
        size = self.config.chunking.chunk_size
        by_row = {row.id: [g for g in row.spans if _is_cut(g, row.output, size)] for row in self.rows}
        return {row_id: spans for row_id, spans in by_row.items() if spans}

    @property
    def longest_cut(self) -> int:
        return max(_length(g) for spans in self.cut.values() for g in spans)

    def lacks_evidence(self, row: _Row) -> bool:
        """Half of a passage is enough for recall, but not for a complete answer."""
        return row.scores.get("recall_at_k", 1) < 1 or row.id in self.cut

    @cached_property
    def smaller_top_k(self) -> tuple[int, float] | None:
        """The smallest top_k that keeps recall high, and that recall, from the stored rankings.

        The first k stored chunks are exactly what the same pipeline returns with top_k = k.
        """
        rows = [row for row in self.rows if row.gold]
        if not rows:
            return None

        def recall(k: int) -> float:
            return fmean(score_retrieval(r.output.retrieved[:k], r.gold, k)[0].value or 0 for r in rows)

        smaller = range(1, self.config.retrieval.top_k)
        position = bisect_left(smaller, HIGH_RECALL, key=recall)
        return (smaller[position], recall(smaller[position])) if position < len(smaller) else None


def diagnose(
    config: PipelineConfig,
    summary: ExperimentSummary,
    results: Sequence[QuestionResult],
    questions: Sequence[Question],
) -> list[Finding]:
    gold = {q.id: q.gold for q in questions}
    rows = [
        _Row(
            id=r.question_id,
            gold=gold.get(r.question_id, []),
            output=r.output,
            scores={s.name: s.value for s in r.scores if s.value is not None},
        )
        for r in results
        if r.output is not None
    ]
    run = _Run(config, summary, rows, [r.question_id for r in results if r.output is None])
    findings = [finding for rule in _RULES if (finding := rule(run))]
    findings.sort(key=lambda f: _SEVERITIES.index(f.severity))
    return _drop_opposite_suggestions(config, findings)


# --- Rules ---


def _failed_questions(run: _Run) -> Finding | None:
    failed, total = run.summary.failed_count, run.summary.question_count
    if not failed:
        return None
    return Finding(
        code="failed_questions",
        severity="high" if failed >= AFFECTED_SHARE * total else "medium",
        title="Some questions failed",
        explanation=f"{failed} of {total} questions ended with an error. They have no scores, so every "
        "average leaves them out.",
        recommendation="Read the error stored with each listed question, fix the cause and run the "
        "experiment again before comparing it with others.",
        evidence=[Evidence(metric="failed_count", value=failed, threshold=0, question_ids=run.failed_ids)],
    )


def _evidence_not_retrieved(run: _Run) -> Finding | None:
    recall = run.mean("recall_at_k")
    if recall is None or recall >= LOW_RECALL:
        return None
    # Evidence cut by a chunk boundary was found, in part. That is a chunking problem with its own rule.
    ids = [r.id for r in run.rows if any(g not in run.cut.get(r.id, []) for g in r.missed())]
    if not ids:
        return None
    return _finding(
        run,
        code="evidence_not_retrieved",
        severity="high",
        title="Evidence is not retrieved",
        explanation=f"Mean recall is {recall:.2f} at top_k = {run.config.retrieval.top_k}. For "
        f"{_count(ids, 'question')}, evidence is not in the retrieved chunks, so the answer cannot use it.",
        advice="Check whether recall rises, and what it costs in precision and latency.",
        evidence=[_evidence("recall_at_k", recall, LOW_RECALL, ids)],
        sample=run.scored("recall_at_k"),
        suggested=_wider_retrieval(run.config),
    )


def _evidence_cut(run: _Run) -> Finding | None:
    rows = [row for row in run.rows if row.spans]
    if not rows or len(run.cut) < AFFECTED_SHARE * len(rows):
        return None
    recall = run.mean("recall_at_k")
    return _finding(
        run,
        code="evidence_cut_by_chunks",
        severity="high" if recall is not None and recall < LOW_RECALL else "medium",
        title="Chunk boundaries cut the evidence",
        explanation=f"Gold passages are cut for {len(run.cut)} of {len(rows)} questions: the retrieved "
        "chunks hold only part of the passage, no single chunk holds half of it, or it is more than twice as "
        f"long as a chunk can be. The longest one has {run.longest_cut} characters; chunk_size is "
        f"{run.config.chunking.chunk_size} and chunk_overlap {run.config.chunking.chunk_overlap}.",
        advice="Check whether fewer passages are cut. This rebuilds the index.",
        evidence=[_evidence("evidence_cut_share", len(run.cut) / len(rows), AFFECTED_SHARE, list(run.cut))],
        sample=len(rows),
        suggested=_roomier_chunks(run.config, run.longest_cut),
    )


def _chunks_too_large(run: _Run) -> Finding | None:
    if _evidence_cut(run):
        return None  # Some evidence already needs more room, so smaller chunks are the wrong experiment.
    ratios: dict[str, float] = {}
    lengths: list[int] = []
    longest = 0
    for row in run.rows:
        pairs = [
            (r.chunk.end - r.chunk.start, _length(g))
            for g in row.spans
            for r in row.output.retrieved
            if relevant_gold(r.chunk, [g])
        ]
        if pairs:
            ratios[row.id] = median(chunk / span for chunk, span in pairs)
            lengths += [chunk for chunk, _ in pairs]
            longest = max(longest, *(span for _, span in pairs))
    if not ratios or (ratio := median(ratios.values())) < LARGE_CHUNK_RATIO:
        return None
    # Start from the real chunk length: with short documents chunk_size can be far above it.
    size = max(MIN_CHUNK_SIZE, longest, int(median(lengths)) // 2)
    chunking = run.config.chunking
    suggested = None
    if size < chunking.chunk_size:
        overlap = min(chunking.chunk_overlap, size // 2)
        suggested = _with(run.config, "chunking", chunk_size=size, chunk_overlap=overlap)
    recall, mrr = run.mean("recall_at_k"), run.mean("mrr")
    weak = (recall is not None and recall < LOW_RECALL) or (mrr is not None and mrr < LOW_MRR)
    return _finding(
        run,
        code="chunks_too_large",
        severity="medium" if weak else "low",
        title="Chunks are far larger than the evidence",
        explanation=f"The typical chunk that holds evidence is {ratio:.0f} times as long as the evidence. "
        "The rest of the chunk is extra text in the vector and in the prompt.",
        advice="Compare recall, ranking and prompt tokens. This rebuilds the index.",
        evidence=[
            _evidence(
                "chunk_to_evidence_ratio",
                ratio,
                LARGE_CHUNK_RATIO,
                [row_id for row_id, value in ratios.items() if value >= LARGE_CHUNK_RATIO],
            )
        ],
        sample=len(ratios),
        suggested=suggested,
    )


def _evidence_ranked_low(run: _Run) -> Finding | None:
    recall, mrr, ndcg = run.mean("recall_at_k"), run.mean("mrr"), run.mean("ndcg_at_k")
    if recall is None or recall < LOW_RECALL:
        return None  # Then MRR and NDCG are low because evidence is missing, not because of its rank.
    evidence = []
    if mrr is not None and mrr < LOW_MRR:
        ids = [r.id for r in run.rows if 0 < r.scores.get("mrr", 0) <= LOW_MRR]
        evidence.append(_evidence("mrr", mrr, LOW_MRR, ids))
    if ndcg is not None and ndcg < LOW_NDCG:
        ids = [r.id for r in run.rows if 0 < r.scores.get("ndcg_at_k", 0) < LOW_NDCG]
        evidence.append(_evidence("ndcg_at_k", ndcg, LOW_NDCG, ids))
    evidence = [e for e in evidence if e.question_ids]
    if not evidence:
        return None
    reranks = run.config.retrieval.rerank
    values = " and ".join(f"{e.metric} is {e.value:.2f}" for e in evidence)
    return _finding(
        run,
        code="evidence_ranked_low",
        severity="medium",
        title="Evidence is retrieved but ranked low",
        explanation=f"Mean recall is {recall:.2f}, but {values}: other chunks are ranked above the evidence."
        + (" The reranker already sets this order." if reranks else ""),
        advice="This shows whether the reranker itself causes the order."
        if reranks
        else "Compare the ranking metrics, and the latency that reranking adds.",
        evidence=evidence,
        sample=run.scored("recall_at_k"),
        suggested=_with(run.config, "retrieval", rerank=not reranks),
    )


def _irrelevant_context(run: _Run) -> Finding | None:
    recall, precision = run.mean("recall_at_k"), run.mean("precision_at_k")
    if recall is None or precision is None or recall < HIGH_RECALL or precision >= LOW_PRECISION:
        return None
    ids = [r.id for r in run.rows if r.scores.get("precision_at_k", 1) < LOW_PRECISION]
    smaller = run.smaller_top_k
    return _finding(
        run,
        code="irrelevant_context",
        severity="low",
        title="Most of the retrieved context is irrelevant",
        explanation=f"Mean recall is {recall:.2f}, but mean precision is only {precision:.2f}: most "
        "retrieved chunks add no evidence."
        + (f" With only the top {smaller[0]} of them, recall would be {smaller[1]:.2f}." if smaller else ""),
        advice="Compare recall, answer quality and prompt tokens."
        if smaller
        else f"No smaller top_k keeps recall at {HIGH_RECALL} in the stored rankings, so improve the ranking "
        "before you cut top_k.",
        evidence=[_evidence("precision_at_k", precision, LOW_PRECISION, ids)],
        sample=run.scored("precision_at_k"),
        suggested=_with(run.config, "retrieval", top_k=smaller[0]) if smaller else None,
    )


def _unsupported_answers(run: _Run) -> Finding | None:
    # Without gold nobody can say whether retrieval worked, so those questions are named, not dropped.
    rows = [row for row in run.rows if not run.lacks_evidence(row)]
    evidence, ids = _bad_answers(run, rows)
    if not evidence:
        return None
    unknown = sum(row.id in ids and not row.gold for row in rows)
    explanation = f"{_values(evidence)}. "
    if unknown < len(ids):
        explanation += f"All the evidence was retrieved for {_count(ids[unknown:], 'bad answer')}, so the "
        explanation += "generation step is the likely cause there. "
    if unknown:
        explanation += f"Bad answers without gold evidence: {unknown}. Retrieval may be the cause there."
    suggested = _less_random(run.config)
    return _finding(
        run,
        code="unsupported_answers",
        severity="high",
        title="Answers are wrong or unsupported although the evidence was retrieved"
        if unknown < len(ids)
        else "Answers are wrong or unsupported",
        explanation=explanation.strip(),
        advice="Compare the same metrics." if suggested else _other_generator(run.config),
        evidence=evidence,
        sample=min(run.scored(e.metric) for e in evidence),
        suggested=suggested,
    )


def _wrong_after_missed_evidence(run: _Run) -> Finding | None:
    rows = [row for row in run.rows if run.lacks_evidence(row)]
    evidence, ids = _bad_answers(run, rows)
    if not evidence:
        return None
    cut = all(row_id in run.cut for row_id in ids)
    return _finding(
        run,
        code="wrong_after_missed_evidence",
        severity="high",
        title="Answers are wrong or unsupported where evidence was missed or cut",
        explanation=f"{_values(evidence)}. Evidence was missed or cut before generation for "
        f"{_count(ids, 'bad answer')}, so look at retrieval there, not at the generation step.",
        advice="Fix retrieval first, then judge the answers again.",
        evidence=evidence,
        sample=min(run.scored(e.metric) for e in evidence),
        suggested=_roomier_chunks(run.config, run.longest_cut) if cut else _wider_retrieval(run.config),
    )


def _bad_citations(run: _Run) -> Finding | None:
    accuracy = run.mean("citation_accuracy")
    if accuracy is None or accuracy >= LOW_CITATION_ACCURACY:
        return None
    # Without retrieved evidence there is nothing correct to cite.
    bad = [
        row
        for row in run.rows
        if row.scores.get("recall_at_k", 0) > 0
        and row.scores.get("citation_accuracy", 1) < LOW_CITATION_ACCURACY
    ]
    if not bad or len(bad) < AFFECTED_SHARE * run.scored("citation_accuracy"):
        return None
    silent = sum(not row.output.answer.citations for row in bad)
    invented = sum(
        not set(row.output.answer.citations) <= {r.rank for r in row.output.retrieved} for row in bad
    )
    suggested = _less_random(run.config)
    return _finding(
        run,
        code="bad_citations",
        severity="medium",
        title="Citations are wrong or missing",
        explanation=f"Mean citation accuracy is {accuracy:.2f}. Although evidence was retrieved, "
        f"{_count(bad, 'answer')} cited badly. Citing nothing: {silent}. Citing mostly chunks without "
        f"evidence: {len(bad) - silent}. Citing a number that no chunk has: {invented}.",
        advice="Compare citation accuracy." if suggested else _other_generator(run.config),
        evidence=[_evidence("citation_accuracy", accuracy, LOW_CITATION_ACCURACY, [row.id for row in bad])],
        sample=run.scored("citation_accuracy"),
        suggested=suggested,
    )


def _slow_stage(run: _Run) -> Finding | None:
    latency = run.summary.latency
    if latency is None or latency.p50_ms < SLOW_P50_MS:
        return None
    stage, stage_ms = max(latency.stage_mean_ms.items(), key=lambda item: item[1])
    limit = DOMINANT_STAGE_SHARE * sum(latency.stage_mean_ms.values())
    if stage_ms < limit:
        return None
    suggested = _faster_stage(run, stage)
    ids = [row.id for row in run.rows if row.output.timings.total_ms >= SLOW_P50_MS]
    return _finding(
        run,
        code="slow_stage",
        severity="medium",
        title=f"{_STAGES[stage]} dominates the latency",
        explanation=f"The median question takes {latency.p50_ms:.0f} ms. {_STAGES[stage]} takes "
        f"{stage_ms:.0f} ms on average, more than all other stages together.",
        advice="Compare latency and quality."
        if suggested
        else "No single setting is known to make this stage faster. Try a faster model or server for it.",
        evidence=[
            _evidence("latency_p50_ms", latency.p50_ms, SLOW_P50_MS, ids),
            _evidence(stage, stage_ms, limit, ids),
        ],
        sample=len(run.rows),
        suggested=suggested,
    )


def _prompt_cost(run: _Run) -> Finding | None:
    summary, n = run.summary, len(run.rows)
    if summary.cost_usd <= 0 or not n or summary.prompt_tokens < LONG_PROMPT_TOKENS * n:
        return None
    limit = PROMPT_RATIO * summary.completion_tokens
    if summary.prompt_tokens < limit:
        return None
    if run.smaller_top_k:
        suggested = _with(run.config, "retrieval", top_k=run.smaller_top_k[0])
    else:
        size = max(MIN_CHUNK_SIZE, run.config.chunking.chunk_size // 2)
        overlap = min(run.config.chunking.chunk_overlap, size // 2)
        suggested = _with(run.config, "chunking", chunk_size=size, chunk_overlap=overlap)
    ids = [row.id for row in run.rows if row.output.answer.prompt_tokens >= LONG_PROMPT_TOKENS]
    return _finding(
        run,
        code="prompt_drives_cost",
        severity="low",
        title="Long prompts drive the cost",
        explanation=f"The run cost {summary.cost_usd:.4g} USD. Tokens per question: "
        f"{summary.prompt_tokens / n:.0f} in the prompt, {summary.completion_tokens / n:.0f} in the answer.",
        advice="Compare cost, recall and answer quality."
        if suggested
        else "The chunks cannot get smaller. Try fewer of them after improving the ranking.",
        evidence=[
            _evidence("cost_usd", summary.cost_usd, None, ids),
            _evidence("prompt_tokens", summary.prompt_tokens, limit, ids),
        ],
        sample=n,
        suggested=suggested,
    )


# Within one severity, findings keep this order. Causes come before their effects.
_RULES: tuple[Callable[[_Run], Finding | None], ...] = (
    _failed_questions,
    _evidence_not_retrieved,
    _evidence_cut,
    _unsupported_answers,
    _wrong_after_missed_evidence,
    _evidence_ranked_low,
    _bad_citations,
    _slow_stage,
    _chunks_too_large,
    _irrelevant_context,
    _prompt_cost,
)


# --- Evidence ---


def _length(span: GoldSpan) -> int:
    return (span.end or 0) - (span.start or 0)


def _is_cut(span: GoldSpan, output: PipelineOutput, chunk_size: int) -> bool:
    if _length(span) > 2 * chunk_size:
        return True  # No chunk can hold half of it, so it can never count as retrieved.
    chunks = [r.chunk for r in output.retrieved if r.chunk.document_id == span.document_id]
    covered: set[int] = set()
    for chunk in chunks:
        covered.update(range(max(chunk.start, span.start or 0), min(chunk.end, span.end or 0)))
    if not covered:
        return False
    hit = any(relevant_gold(chunk, [span]) for chunk in chunks)
    return not hit or len(covered) < WHOLE_SPAN * _length(span)


def _bad_answers(run: _Run, rows: list[_Row]) -> tuple[list[Evidence], list[str]]:
    """Weak answer metrics with the bad questions among `rows`, then all those questions, no gold first."""
    limits = {"faithfulness": LOW_FAITHFULNESS, "hallucination": HIGH_HALLUCINATION}
    # Token F1 against a short reference is low for right answers too, so it cannot prove an answer wrong.
    if not run.heuristic("answer_correctness"):
        limits["answer_correctness"] = LOW_CORRECTNESS

    def bad(metric: str, value: float) -> bool:
        return value > limits[metric] if metric == "hallucination" else value < limits[metric]

    evidence = []
    for metric, limit in limits.items():
        mean = run.mean(metric)
        if mean is None or not bad(metric, mean):
            continue
        ids = [r.id for r in rows if metric in r.scores and bad(metric, r.scores[metric])]
        if ids and len(ids) >= AFFECTED_SHARE * run.scored(metric):
            evidence.append(_evidence(metric, mean, limit, ids))
    blamed = {row_id for e in evidence for row_id in e.question_ids}
    return evidence, [r.id for r in sorted(rows, key=lambda r: bool(r.gold)) if r.id in blamed]


def _evidence(metric: str, value: float, threshold: float | None, ids: list[str]) -> Evidence:
    return Evidence(metric=metric, value=value, threshold=threshold, question_ids=ids)


def _count(items: Sized | int, noun: str) -> str:
    n = items if isinstance(items, int) else len(items)
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _values(evidence: list[Evidence]) -> str:
    return "Mean " + ", mean ".join(f"{e.metric} is {e.value:.2f}" for e in evidence)


def _finding(
    run: _Run,
    *,
    code: str,
    severity: Severity,
    title: str,
    explanation: str,
    advice: str,
    evidence: list[Evidence],
    sample: int,
    suggested: PipelineConfig | None,
) -> Finding:
    heuristic = [e.metric for e in evidence if run.heuristic(e.metric)]
    if heuristic:
        explanation += f" These scores are heuristic, not LLM-judged: {', '.join(heuristic)}."
    if sample < MIN_SAMPLE:
        severity = "low"
        explanation += f" Only {_count(sample, 'question')} measured, so this is a hint, not a conclusion."
    if suggested:
        changes = _changes(run.config, suggested).items()
        settings = " and ".join(f"{field} from {old} to {new}" for field, (old, new) in changes)
        advice = f"Run an experiment that changes {settings}. {advice}"
    return Finding(
        code=code,
        severity=severity,
        title=title,
        explanation=explanation,
        recommendation=advice,
        evidence=evidence,
        suggested_config=suggested,
    )


# --- Suggested configurations. None means there is no valid change left. ---


def _with(config: PipelineConfig, section: str, **values: Any) -> PipelineConfig | None:
    raw = config.model_dump()
    raw[section] |= values
    changed = PipelineConfig.model_validate(raw)
    return changed if changed != config else None


def _wider_retrieval(config: PipelineConfig) -> PipelineConfig | None:
    """The next step that can bring in evidence that is not in the top k."""
    retrieval = config.retrieval
    if retrieval.top_k < DEFAULT_TOP_K:
        pool = max(retrieval.candidate_k, DEFAULT_TOP_K)
        return _with(config, "retrieval", top_k=DEFAULT_TOP_K, candidate_k=pool)
    if retrieval.mode == "dense":
        return _with(config, "retrieval", mode="hybrid")
    # Reranking can only bring in new chunks if the pool is larger than top_k.
    if not retrieval.rerank and retrieval.candidate_k > retrieval.top_k:
        return _with(config, "retrieval", rerank=True)
    if retrieval.candidate_k < MAX_CANDIDATE_K:
        return _with(config, "retrieval", candidate_k=min(MAX_CANDIDATE_K, 2 * retrieval.candidate_k))
    return _with(config, "retrieval", top_k=min(MAX_TOP_K, 2 * retrieval.top_k))


def _roomier_chunks(config: PipelineConfig, longest: int) -> PipelineConfig | None:
    size, overlap = config.chunking.chunk_size, config.chunking.chunk_overlap
    # An overlap as long as the evidence puts every such passage whole into at least one chunk.
    if overlap < longest <= size // 2:
        return _with(config, "chunking", chunk_overlap=longest)
    if size < MAX_CHUNK_SIZE:
        return _with(config, "chunking", chunk_size=min(MAX_CHUNK_SIZE, max(2 * size, longest)))
    return _with(config, "chunking", chunk_overlap=size // 2)


def _less_random(config: PipelineConfig) -> PipelineConfig | None:
    # The mock ignores the temperature, so changing it there would test nothing.
    return _with(config, "generation", temperature=0.0) if config.generation.provider != "mock" else None


def _other_generator(config: PipelineConfig) -> str:
    if config.generation.provider == "mock":
        return (
            "The mock only quotes sentences. Run the same pipeline with an LLM before you judge its answers."
        )
    return "Read the listed answers next to their chunks, then try another generation model."


def _faster_stage(run: _Run, stage: str) -> PipelineConfig | None:
    config, retrieval = run.config, run.config.retrieval
    if stage == "rerank_ms":
        if retrieval.candidate_k == retrieval.top_k:
            return _with(config, "retrieval", rerank=False)
        return _with(config, "retrieval", candidate_k=max(retrieval.top_k, retrieval.candidate_k // 2))
    if stage == "search_ms":
        return _with(config, "retrieval", mode="dense")
    if stage == "embed_ms":  # MiniLM has half the layers of bge-small.
        raw = config.model_dump() | {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"}
        changed = PipelineConfig.model_validate(raw)
        return changed if changed != config else None
    # A lower limit only shortens answers that come near it.
    limit = config.generation.max_tokens
    if run.summary.completion_tokens < limit // 2 * len(run.rows):
        return None
    return _with(config, "generation", max_tokens=max(MIN_MAX_TOKENS, limit // 2))


def _changes(old: PipelineConfig, new: PipelineConfig) -> dict[str, tuple[Any, Any]]:
    before, after = _flat(old), _flat(new)
    return {field: (before[field], after[field]) for field in before if before[field] != after[field]}


def _flat(config: PipelineConfig) -> dict[str, Any]:
    raw = config.model_dump()
    flat = {"embedding_model": raw.pop("embedding_model")}
    return flat | {f"{section}.{name}": v for section, fields in raw.items() for name, v in fields.items()}


def _drop_opposite_suggestions(config: PipelineConfig, findings: list[Finding]) -> list[Finding]:
    """Keep one direction per field: the one of the first, most severe finding."""
    claimed: dict[str, tuple[object, str]] = {}
    kept = []
    for finding in findings:
        changes = _changes(config, finding.suggested_config) if finding.suggested_config else {}
        directions = {
            field: new > old if isinstance(new, int | float) and not isinstance(new, bool) else new
            for field, (old, new) in changes.items()
        }
        clash = next((f for f, d in directions.items() if f in claimed and claimed[f][0] != d), None)
        if clash:
            text = f'"{claimed[clash][1]}" asks for the opposite change of {clash}. '
            text += "Work on that finding first, then measure this one again."
            finding = finding.model_copy(update={"suggested_config": None, "recommendation": text})
        else:
            for field, direction in directions.items():
                claimed.setdefault(field, (direction, finding.title))
        kept.append(finding)
    return kept
