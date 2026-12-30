import logging
import sys
from types import ModuleType

import pytest

from rageval.config import Settings
from rageval.contracts import (
    Answer,
    Chunk,
    GoldSpan,
    PipelineOutput,
    Question,
    RetrievedChunk,
    StageTimings,
)
from rageval.evaluation import generation
from rageval.evaluation.generation import build_judge, live_judge_available

VECTORS = {"question": [1.0, 0.0], "same": [2.0, 0.0], "close": [3.0, 4.0], "opposite": [-1.0, 0.0]}


@pytest.fixture(autouse=True)
def embed_calls(monkeypatch) -> list[tuple]:
    """Stands in for the ONNX model. Known texts get fixed vectors, all others the question's vector."""
    calls = []

    def embed_dense(texts, model, settings, *, kind):
        calls.append((list(texts), model, kind))
        return [VECTORS.get(text, [1.0, 0.0]) for text in texts]

    fake = ModuleType("rageval.rag.embedding")
    fake.embed_dense = embed_dense
    monkeypatch.setitem(sys.modules, "rageval.rag", ModuleType("rageval.rag"))
    monkeypatch.setitem(sys.modules, "rageval.rag.embedding", fake)
    return calls


def settings(**values) -> Settings:
    return Settings(_env_file=None, **{"llm_api_key": None, **values})


def output(answer: str, *texts: str, citations: list[int] | None = None) -> PipelineOutput:
    chunks = [
        Chunk(document_id=f"d{i}", index=0, text=text, start=0, end=len(text))
        for i, text in enumerate(texts, start=1)
    ]
    return PipelineOutput(
        retrieved=[RetrievedChunk(rank=i, score=1, chunk=c) for i, c in enumerate(chunks, start=1)],
        answer=Answer(text=answer, citations=citations or [], provider="mock", model="mock"),
        timings=StageTimings(),
    )


def judge(answer: str, *texts: str, reference: str | None = None, gold=(), citations=None) -> dict:
    question = Question(id="q", text="question", reference_answer=reference, gold=list(gold))
    scores = build_judge(settings()).score(question, output(answer, *texts, citations=citations))
    assert [s.name for s in scores] == [
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "citation_accuracy",
        "hallucination",
    ]
    return {s.name: s for s in scores}


def test_heuristic_providers():
    providers = {name: s.provider for name, s in judge("Yes.", "text").items()}
    assert providers.pop("citation_accuracy") == "exact"
    assert set(providers.values()) == {"heuristic"}


def test_faithfulness_and_hallucination():
    # Sentence 1: drone, flies, forty, minutes: 4 of 4 found. Sentence 2: costs, nine, euros, drone: 1 of 4.
    # Faithfulness (1 + 0.25) / 2 = 0.625. One of two sentences is below half.
    scores = judge(
        "The drone flies forty minutes [1]. It costs nine euros, drone!", "A drone flies", "for forty minutes"
    )
    assert scores["faithfulness"].value == 0.625
    assert scores["hallucination"].value == 0.5


def test_exactly_half_supported_is_not_a_hallucination():
    scores = judge("Drone battery.", "drone")
    assert (scores["faithfulness"].value, scores["hallucination"].value) == (0.5, 0.0)


def test_decimal_numbers_are_one_word():
    # "3.5" must not be supported by "3" and "5", nor split the sentence.
    assert judge("3.5 kg", "3 and 5 kg")["faithfulness"].value == 0.5


def test_no_retrieved_text_supports_nothing():
    scores = judge("Drone battery.")
    assert (scores["faithfulness"].value, scores["hallucination"].value) == (0.0, 1.0)


def test_answer_correctness_is_token_f1():
    # Answer: a, red, red, drone. Reference: red, drone, flies. Overlap red, drone = 2.
    # Precision 2/4, recall 2/3, F1 = 2 * 2 / (4 + 3) = 0.5714. The marker is not a token.
    scores = judge("A red, red drone [2].", reference="Red drone flies")
    assert scores["answer_correctness"].value == pytest.approx(0.5714, abs=1e-4)
    assert judge("Same words", reference="same WORDS.")["answer_correctness"].value == 1
    assert judge("alpha", reference="beta")["answer_correctness"].value == 0


def test_no_reference_answer():
    score = judge("alpha")["answer_correctness"]
    assert (score.value, score.detail) == (None, "no reference answer")


def test_answer_relevancy_is_a_clamped_cosine(embed_calls):
    assert judge("same")["answer_relevancy"].value == pytest.approx(1.0)
    assert judge("close")["answer_relevancy"].value == pytest.approx(0.6)  # 3 / (1 * 5)
    assert judge("opposite")["answer_relevancy"].value == 0
    assert {model for _, model, _ in embed_calls} == {"BAAI/bge-small-en-v1.5"}


@pytest.mark.parametrize("answer", ["", "  \n", "[1]"])
def test_empty_answer(answer):
    scores = judge(answer, "text", reference="something")
    for name in ("faithfulness", "answer_relevancy", "hallucination"):
        assert (scores[name].value, scores[name].detail) == (None, "empty answer")
    assert scores["answer_correctness"].value == 0


def test_answer_without_content_words_has_nothing_to_check():
    scores = judge("It is.", "text")
    assert scores["faithfulness"].value is None and scores["faithfulness"].detail
    assert scores["hallucination"].value is None and scores["hallucination"].detail
    assert scores["answer_relevancy"].value is not None


def test_citation_accuracy():
    gold = [GoldSpan(document_id="d1"), GoldSpan(document_id="d2", start=0, end=4)]

    def value(citations):
        return judge("x", "text", "text", "text", gold=gold, citations=citations)["citation_accuracy"].value

    assert value([1, 2]) == 1
    assert value([1, 3]) == 0.5
    assert value([1, 2, 9]) == pytest.approx(0.6667, abs=1e-4)  # rank 9 was never retrieved
    assert value([1, 1, 3]) == 0.5  # distinct ranks
    assert value([]) == 0


def test_citation_accuracy_without_gold():
    score = judge("x", "text", citations=[1])["citation_accuracy"]
    assert (score.value, score.detail, score.provider) == (None, "no gold evidence", "exact")


def test_live_judge_needs_a_key_and_ragas(monkeypatch):
    installed = {"ragas"}
    monkeypatch.setattr(generation, "find_spec", lambda name: name if name in installed else None)
    assert live_judge_available(settings(llm_api_key="k"))
    assert not live_judge_available(settings())
    installed.clear()
    assert not live_judge_available(settings(llm_api_key="k"))
    # A key alone changes nothing: every judged metric falls back to the heuristic.
    question = Question(id="q", text="question")
    scores = build_judge(settings(llm_api_key="k")).score(question, output("Yes.", "text"))
    assert {s.provider for s in scores} == {"heuristic", "exact"}


def test_a_failing_live_metric_is_none_and_never_shows_the_key(monkeypatch, caplog):
    def fail(question, answer, contexts):
        raise RuntimeError("401 for key sk-secret")

    monkeypatch.setattr(generation, "find_spec", lambda name: name if name == "ragas" else None)
    live = {name: fail for name in ("faithfulness", "answer_relevancy")}
    live["answer_correctness"] = lambda question, answer, contexts: float("nan")
    monkeypatch.setattr(generation, "_ragas_scorers", lambda settings: live)
    question = Question(id="q", text="question", reference_answer="r")
    with caplog.at_level(logging.DEBUG):
        scores = build_judge(settings(llm_api_key="sk-secret")).score(question, output("Yes.", "text"))
    by_name = {s.name: s for s in scores}
    for name in ("faithfulness", "answer_relevancy", "answer_correctness"):
        assert (by_name[name].value, by_name[name].provider) == (None, "ragas")
        assert by_name[name].detail
    assert by_name["hallucination"].provider == "heuristic"
    assert "RuntimeError" in caplog.text
    assert "sk-secret" not in caplog.text + str(scores)
