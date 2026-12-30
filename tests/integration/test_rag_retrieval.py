import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from rageval.config import Settings
from rageval.contracts import Document, PipelineConfig
from rageval.rag import index as index_module
from rageval.rag.index import VectorIndex
from rageval.rag.ingest import parse_document
from rageval.rag.pipeline import RagPipeline

pytestmark = [pytest.mark.integration, pytest.mark.models]

SAMPLE = Path(__file__).parents[2] / "data" / "sample"
DOCUMENTS = [
    Document(id=path.stem, title=path.stem, text=parse_document(path.name, path.read_bytes()))
    for path in sorted((SAMPLE / "documents").glob("*.md"))
]
QUESTIONS = json.loads((SAMPLE / "questions.json").read_text(encoding="utf-8"))["questions"]
CHUNKING = {"chunk_size": 400, "chunk_overlap": 50}
DENSE = PipelineConfig(chunking=CHUNKING)
MODES = {
    "dense": DENSE,
    "hybrid": PipelineConfig(chunking=CHUNKING, retrieval={"mode": "hybrid"}),
    "reranked": PipelineConfig(chunking=CHUNKING, retrieval={"mode": "hybrid", "rerank": True}),
}


@pytest.fixture(scope="module")
def settings():
    return Settings(qdrant_prefix=f"ragtest{uuid4().hex[:8]}", llm_api_key=None)


@pytest.fixture(scope="module")
def client(settings):
    client = QdrantClient(url=settings.qdrant_url, timeout=30)
    yield client
    for collection in client.get_collections().collections:
        if collection.name.startswith(f"{settings.qdrant_prefix}_"):
            client.delete_collection(collection.name)
    client.close()


@pytest.fixture(scope="module")
def index(client, settings):
    return VectorIndex(client, settings)


@pytest.fixture(scope="module")
def sample(index):
    started = perf_counter()
    name = index.ensure(uuid4(), 1, DOCUMENTS, DENSE)
    print(f"\nindexed {len(DOCUMENTS)} documents in {perf_counter() - started:.1f} s with model loading")
    return name


def names(client, settings):
    return {c.name for c in client.get_collections().collections if c.name.startswith(settings.qdrant_prefix)}


def test_ensure_is_idempotent(index, sample, client, settings, monkeypatch):
    assert client.count(sample).count > len(DOCUMENTS)
    dataset_id = uuid4()
    name = index.ensure(dataset_id, 1, DOCUMENTS[:1], DENSE)
    assert name == f"{settings.qdrant_prefix}_{dataset_id.hex}_v1_{DENSE.index_hash()}"
    monkeypatch.setattr(index, "_build", lambda *a: pytest.fail("built twice"))
    assert index.ensure(dataset_id, 1, DOCUMENTS[:1], MODES["hybrid"]) == name


def test_half_built_collection_is_rebuilt(index, client, monkeypatch):
    dataset_id = uuid4()
    real, calls = index_module.embed_sparse, []

    def fail_on_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("stopped")
        return real(*args, **kwargs)

    monkeypatch.setattr(index_module, "UPSERT_SIZE", 2)
    monkeypatch.setattr(index_module, "embed_sparse", fail_on_second_batch)
    with pytest.raises(RuntimeError, match="stopped"):
        index.ensure(dataset_id, 1, DOCUMENTS[:1], DENSE)
    [half] = [c.name for c in client.get_collections().collections if dataset_id.hex in c.name]
    assert client.count(half).count == 2

    assert index.ensure(dataset_id, 1, DOCUMENTS[1:2], DENSE) == half
    points, _ = client.scroll(half, limit=100)
    assert len(points) > 2
    assert {p.payload["document_id"] for p in points} == {DOCUMENTS[1].id}


def test_older_version_is_removed_and_delete_dataset_spares_others(index, sample, client, settings):
    dataset_id = uuid4()
    other_chunking = PipelineConfig(chunking={"strategy": "sentence", "chunk_size": 400})
    old = index.ensure(dataset_id, 9, DOCUMENTS[:1], DENSE)
    new = index.ensure(dataset_id, 10, DOCUMENTS[:1], DENSE)
    sibling = index.ensure(dataset_id, 10, DOCUMENTS[:1], other_chunking)
    assert {new, sibling, sample} <= names(client, settings) and old not in names(client, settings)

    index.delete_dataset(dataset_id)
    left = names(client, settings)
    assert sample in left and not {new, sibling} & left
    index.delete_dataset(dataset_id)


def test_dataset_without_documents(index):
    config = MODES["reranked"]
    name = index.ensure(uuid4(), 1, [], config)
    assert index.search(name, "anything", config)[0] == []


@pytest.mark.parametrize("mode", MODES)
def test_right_document_is_in_the_top_five(index, sample, settings, mode):
    config = MODES[mode]
    pipeline = RagPipeline(config, index, settings)
    first = top = 0
    outputs = []
    for question in QUESTIONS:
        output = pipeline.run(sample, question["text"])
        outputs.append(output)
        expected = {evidence["document"] for evidence in question["evidence"]}
        found = [r.chunk.document_id in expected for r in output.retrieved]
        first += found[0]
        top += any(found)
        assert [r.rank for r in output.retrieved] == [1, 2, 3, 4, 5]
        assert [r.score for r in output.retrieved] == sorted(
            (r.score for r in output.retrieved), reverse=True
        )
        assert set(output.answer.citations) <= {1, 2, 3, 4, 5}
    stages = {
        stage: round(sum(getattr(o.timings, stage) for o in outputs) / len(outputs), 1)
        for stage in ("embed_ms", "search_ms", "rerank_ms", "generate_ms")
    }
    print(f"\n{mode}: top-1 {first}/{len(QUESTIONS)}, top-5 {top}/{len(QUESTIONS)}, mean {stages}")
    assert top >= 0.8 * len(QUESTIONS)


def test_search_pool_and_repeatability(index, sample):
    question = QUESTIONS[0]["text"]
    pool, timings = index.search(sample, question, MODES["reranked"])
    assert len(pool) == MODES["reranked"].retrieval.candidate_k
    assert timings.embed_ms > 0 and timings.search_ms > 0
    assert len(index.search(sample, question, MODES["hybrid"])[0]) == 5
    for _ in range(10):
        assert index.search(sample, question, MODES["reranked"])[0] == pool
    # A query with only stop words has an empty sparse vector.
    assert len(index.search(sample, "what is it", MODES["hybrid"])[0]) == 5


def test_full_run_answers_from_the_right_document(index, sample, settings):
    pipeline = RagPipeline(MODES["reranked"], index, settings)
    output = pipeline.run(sample, "How many days of paid annual leave do permanent employees get?")
    assert "27 days of paid annual leave" in output.answer.text
    cited = output.retrieved[output.answer.citations[0] - 1].chunk
    assert cited.document_id == "leave-policy"
    source = next(d for d in DOCUMENTS if d.id == "leave-policy")
    assert source.text[cited.start : cited.end] == cited.text
    assert output.timings.rerank_ms > 1
