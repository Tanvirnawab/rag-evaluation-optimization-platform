"""Scores for generated answers. The definitions are in docs/architecture.md, "Metric semantics"."""

import asyncio
import json
import logging
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from importlib.util import find_spec
from math import hypot, isfinite
from statistics import fmean
from typing import Literal, Protocol

import httpx

from rageval.config import Settings
from rageval.contracts import (
    GENERATION_METRICS,
    NOTHING_FOUND,
    MetricScore,
    PipelineOutput,
    Question,
    ScoreProvider,
)
from rageval.evaluation.retrieval import NO_GOLD, relevant_gold
from rageval.rag.llm import MAX_RETRIES, reserve_turn

logger = logging.getLogger(__name__)

# Gets the question, the answer without citation markers and the retrieved texts.
Scorer = Callable[[Question, str, list[str]], float]

_NOTHING_RETRIEVED = "nothing was retrieved"
_MARKER = re.compile(r"\s*\[\d+\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN = re.compile(r"\d+(?:[.,]\d+)+|\w+")
_STOP_WORDS = frozenset(
    "a an and any are as at be been but by can could did do does for from had has have he her his i if in"
    " into is it its may me my no not of on or our she should so some than that the their them then there"
    " these they this those to was we were what when where which who will with would you your".split()
)


class Judge(Protocol):
    def score(self, question: Question, output: PipelineOutput) -> list[MetricScore]: ...


class _NotApplicable(Exception):
    """The metric has no meaning for this answer. The message becomes the score's detail."""


def live_judge_available(settings: Settings) -> bool:
    return settings.llm_configured and find_spec("ragas") is not None


def build_judge(settings: Settings) -> Judge:
    live: dict[str, tuple[ScoreProvider, Scorer]] = {}
    if live_judge_available(settings):
        live |= {name: ("ragas", scorer) for name, scorer in _ragas_scorers(settings).items()}
    if settings.llm_configured and find_spec("deepeval") is not None:
        live["hallucination"] = ("deepeval", _deepeval_hallucination(settings))
    heuristic = {
        "faithfulness": _heuristic_faithfulness,
        "answer_correctness": _heuristic_correctness,
        "hallucination": _heuristic_hallucination,
    }
    if "answer_relevancy" not in live:
        heuristic["answer_relevancy"] = _heuristic_relevancy(settings)
    return _Judge({name: ("heuristic", scorer) for name, scorer in heuristic.items()} | live)


class _Judge:
    def __init__(self, scorers: dict[str, tuple[ScoreProvider, Scorer]]) -> None:
        self._scorers = scorers

    def score(self, question: Question, output: PipelineOutput) -> list[MetricScore]:
        answer = _MARKER.sub("", output.answer.text).strip()
        contexts = [r.chunk.text for r in output.retrieved]
        return [
            _citation_accuracy(question, output)
            if name == "citation_accuracy"
            else self._judged(name, question, answer, contexts)
            for name in GENERATION_METRICS
        ]

    def _judged(self, name: str, question: Question, answer: str, contexts: list[str]) -> MetricScore:
        provider, scorer = self._scorers[name]

        def result(value: float | None, detail: str | None = None) -> MetricScore:
            return MetricScore(name=name, value=value, provider=provider, detail=detail)

        if name == "answer_correctness" and not question.reference_answer:
            return result(None, "no reference answer")
        if not answer:
            # Saying nothing is never correct, but there is nothing to check for the other metrics.
            return result(0.0) if name == "answer_correctness" else result(None, "empty answer")
        try:
            value = float(scorer(question, answer, contexts))
        except _NotApplicable as exc:
            return result(None, str(exc))
        except Exception as exc:
            if provider == "heuristic":
                raise
            # Only the type: messages from the client can contain the key or the document text.
            # RAGAS wraps every failure in the same exception, so the cause is the useful one.
            reason = type(exc.__cause__ or exc).__name__
            logger.warning("%s: %s call failed with %s", name, provider, reason)
            return result(None, f"{provider} call failed: {reason}")
        if not isfinite(value):
            return result(None, f"{provider} returned no score")
        return result(min(1.0, max(0.0, value)))


def _citation_accuracy(question: Question, output: PipelineOutput) -> MetricScore:
    value, detail = None, NO_GOLD
    if question.gold:
        cited = set(output.answer.citations)
        good = {r.rank for r in output.retrieved if relevant_gold(r.chunk, question.gold)}
        value, detail = len(cited & good) / len(cited) if cited else 0.0, None
    return MetricScore(name="citation_accuracy", value=value, provider="exact", detail=detail)


# --- Heuristics ---


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _support(answer: str, contexts: list[str]) -> list[float]:
    """For each sentence of the answer, the share of its content words found in the retrieved text."""
    # shortcut: only the mock's own sentence counts as "nothing found". A real LLM words it in many ways and
    # gets a low score for it, use a live judge when that starts to matter.
    if answer == NOTHING_FOUND:
        return [1.0]
    known = {token for text in contexts for token in _tokens(text)}
    sentences = [set(_tokens(s)) - _STOP_WORDS for s in _SENTENCE_END.split(answer)]
    shares = [len(words & known) / len(words) for words in sentences if words]
    if not shares:
        raise _NotApplicable("no content words in the answer")
    return shares


def _heuristic_faithfulness(question: Question, answer: str, contexts: list[str]) -> float:
    return fmean(_support(answer, contexts))


def _heuristic_hallucination(question: Question, answer: str, contexts: list[str]) -> float:
    return fmean(share < 0.5 for share in _support(answer, contexts))


def _heuristic_correctness(question: Question, answer: str, contexts: list[str]) -> float:
    given, expected = Counter(_tokens(answer)), Counter(_tokens(question.reference_answer or ""))
    return 2 * (given & expected).total() / max(1, given.total() + expected.total())


def _heuristic_relevancy(settings: Settings) -> Scorer:
    # Imported here so that a live judge does not need the local embedding models.
    from rageval.rag.embedding import embed_dense

    def embed(text: str, kind: Literal["query", "passage"]) -> list[float]:
        return embed_dense([text], "BAAI/bge-small-en-v1.5", settings, kind=kind)[0]

    embed("load the model now, not during the first question", "query")

    def score(question: Question, answer: str, contexts: list[str]) -> float:
        a, b = embed(question.text, "query"), embed(answer, "passage")
        return sum(x * y for x, y in zip(a, b, strict=True)) / (hypot(*a) * hypot(*b))

    return score


# --- Live metrics ---


def _ragas_scorers(settings: Settings) -> dict[str, Scorer]:
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # read once, when RAGAS is first used
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, Faithfulness

    async def wait_turn(request: httpx.Request) -> None:
        await asyncio.sleep(reserve_turn(json.loads(request.content)["model"], settings))

    def run(metric_type: type, sample: dict[str, object]) -> float:
        async def call() -> float:
            # A client per call: its connections cannot outlive the event loop that asyncio.run closes.
            async with AsyncOpenAI(
                base_url=settings.llm_base_url,
                api_key=_key(settings),
                timeout=settings.llm_timeout_s,
                max_retries=MAX_RETRIES,
                # At this level because RAGAS decides itself how many requests a score takes.
                http_client=DefaultAsyncHttpxClient(event_hooks={"request": [wait_turn]}),
            ) as client:
                # The default of 1024 tokens cuts off the verdicts for a long answer.
                parts = {"llm": llm_factory(_model(settings), client=client, max_tokens=4096)}
                if metric_type is not Faithfulness:
                    parts["embeddings"] = OpenAIEmbeddings(client, settings.judge_embedding_model)
                return (await metric_type(**parts).ascore(**sample)).value

        return asyncio.run(call())

    def faithfulness(question: Question, answer: str, contexts: list[str]) -> float:
        if not contexts:
            raise _NotApplicable(_NOTHING_RETRIEVED)
        return run(
            Faithfulness, {"user_input": question.text, "response": answer, "retrieved_contexts": contexts}
        )

    def relevancy(question: Question, answer: str, contexts: list[str]) -> float:
        return run(AnswerRelevancy, {"user_input": question.text, "response": answer})

    def correctness(question: Question, answer: str, contexts: list[str]) -> float:
        return run(
            AnswerCorrectness,
            {"user_input": question.text, "response": answer, "reference": question.reference_answer},
        )

    return {
        "faithfulness": faithfulness,
        "answer_relevancy": relevancy,
        "answer_correctness": correctness,
    }


def _deepeval_hallucination(settings: Settings) -> Scorer:
    # Without these DeepEval sends usage data, creates .deepeval/ and loads .env from the working directory.
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
    from deepeval.metrics import HallucinationMetric
    from deepeval.models import LocalModel
    from deepeval.test_case import LLMTestCase

    # LocalModel means "any OpenAI-compatible endpoint". It never reads OPENAI_API_KEY.
    model = LocalModel(
        model=_model(settings),
        api_key=_key(settings),
        base_url=settings.llm_base_url,
        temperature=0,
        timeout=settings.llm_timeout_s,
    )

    def score(question: Question, answer: str, contexts: list[str]) -> float:
        if not contexts:
            raise _NotApplicable(_NOTHING_RETRIEVED)
        metric = HallucinationMetric(model=model, eval_mode="llm", include_reason=False, async_mode=False)
        # Before the call, or the wait would use up DeepEval's own time limit.
        time.sleep(reserve_turn(_model(settings), settings))
        metric.measure(
            LLMTestCase(input=question.text, actual_output=answer, context=contexts), _show_indicator=False
        )
        if not metric.verdicts:  # DeepEval would call this a perfect score
            raise ValueError("the judge returned no verdicts")
        # DeepEval 4.3.7 scores the share of chunks the answer agrees with. Ours is the share it contradicts.
        return 1 - metric.score

    return score


def _model(settings: Settings) -> str:
    return settings.judge_model or settings.llm_model


def _key(settings: Settings) -> str:
    return settings.llm_api_key.get_secret_value() if settings.llm_api_key else ""
