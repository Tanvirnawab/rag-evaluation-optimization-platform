"""Each test fails under a small breakage that no other test noticed. No services or models needed."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from qdrant_client.models import SparseVector

from rageval.config import Settings
from rageval.contracts import (
    Answer,
    Chunk,
    ChunkingConfig,
    Document,
    GoldSpan,
    MetricScore,
    PipelineConfig,
    PipelineOutput,
    Question,
    QuestionResult,
    RetrievedChunk,
    StageTimings,
)
from rageval.evaluation.aggregate import summarize
from rageval.evaluation.generation import build_judge
from rageval.evaluation.retrieval import score_retrieval
from rageval.rag import embedding, index, ingest
from rageval.rag.chunking import chunk_document

SETTINGS = Settings.model_construct()


def test_a_score_of_zero_counts_in_the_mean():
    results = [
        QuestionResult(question_id=str(i), scores=[MetricScore(name="mrr", value=value, provider="exact")])
        for i, value in enumerate((1.0, 0.0))
    ]
    metric = summarize(results).metrics["mrr"]
    assert (metric.mean, metric.n) == (0.5, 2)


def test_repeated_gold_does_not_add_weight():
    # A twice and B once are two items. Only A is found, so recall is 1/2 and not 2/3.
    a, b = (GoldSpan(document_id=d, start=0, end=9) for d in "ab")
    found = RetrievedChunk(
        rank=1, score=1, chunk=Chunk(document_id="a", index=0, text="x" * 9, start=0, end=9)
    )
    assert score_retrieval([found], [a, a, b], 5)[0].value == 0.5


def test_relevancy_embeds_the_question_as_a_query(monkeypatch):
    calls = []

    def embed(texts, model, settings, *, kind):
        calls.append((texts[0], kind))
        return [[1.0, 0.0]]

    monkeypatch.setattr(embedding, "embed_dense", embed)
    output = PipelineOutput(
        retrieved=[], answer=Answer(text="Seven.", provider="mock", model="mock"), timings=StageTimings()
    )
    build_judge(SETTINGS).score(Question(id="1", text="When?"), output)
    assert ("When?", "query") in calls
    assert ("Seven.", "passage") in calls


def test_keyword_search_embeds_a_question_as_a_query(monkeypatch):
    class Encoder:
        def embed(self, texts):
            raise AssertionError("a question was embedded as a passage")

        def query_embed(self, texts):
            return [type("Vector", (), {"indices": np.array([1]), "values": np.array([1.0])}) for _ in texts]

    monkeypatch.setattr(embedding, "load_model", lambda *args: Encoder())
    assert embedding.embed_sparse(["q"], SETTINGS, kind="query")[0].values == [1.0]


def test_hybrid_mode_asks_for_keyword_matches_too(monkeypatch):
    client = MagicMock()
    client.query_points.return_value.points = []
    sparse = SparseVector(indices=[1], values=[1.0])
    monkeypatch.setattr(index, "embed_dense", lambda *args, **kwargs: [[1.0, 0.0]])
    monkeypatch.setattr(index, "embed_sparse", lambda *args, **kwargs: [sparse])
    config = PipelineConfig(retrieval={"mode": "hybrid", "candidate_k": 30})
    index.VectorIndex(client, SETTINGS).search("c", "q", config)
    asked = {p.using: (p.query, p.limit) for p in client.query_points.call_args.kwargs["prefetch"]}
    assert asked == {"dense": ([1.0, 0.0], 30), "sparse": (sparse, 30)}


def test_recursive_overlap_starts_at_a_word():
    text = " ".join(f"word{n:03}" for n in range(100))
    chunks = chunk_document(
        Document(id="d", title="t", text=text),
        ChunkingConfig(strategy="recursive", chunk_size=100, chunk_overlap=20),
    )
    assert len(chunks) > 1
    assert all(chunk.text.startswith("word") for chunk in chunks)
    assert all(after.start < before.end for before, after in zip(chunks, chunks[1:], strict=False))


def test_lone_surrogates_from_a_pdf_are_dropped(monkeypatch):
    page = type("Page", (), {"extract_text": lambda self: "a\ud800b"})()
    reader = type("Reader", (), {"is_encrypted": False, "pages": [page]})()
    monkeypatch.setattr(ingest, "PdfReader", lambda data: reader)
    assert ingest.parse_document("a.pdf", b"") == "ab"


@pytest.mark.xfail(strict=True, reason="BUG: an answer that admits it found nothing counts as hallucinated")
def test_saying_that_nothing_was_found_is_not_a_hallucination(monkeypatch):
    from rageval.rag.pipeline import mock_answer

    monkeypatch.setattr(embedding, "embed_dense", lambda *args, **kwargs: [[1.0, 0.0]])
    text = "The gate opens at seven."
    retrieved = [
        RetrievedChunk(
            rank=1, score=1, chunk=Chunk(document_id="d", index=0, text=text, start=0, end=len(text))
        )
    ]
    question = Question(id="1", text="Who won the chess final?")
    output = PipelineOutput(
        retrieved=retrieved, answer=mock_answer(question.text, retrieved), timings=StageTimings()
    )
    scores = {s.name: s.value for s in build_judge(SETTINGS).score(question, output)}
    assert scores["hallucination"] in (None, 0)
