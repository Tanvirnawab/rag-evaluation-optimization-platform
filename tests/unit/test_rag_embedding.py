import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from rageval.config import Settings
from rageval.contracts import Chunk, RetrievalConfig, RetrievedChunk
from rageval.rag import embedding
from rageval.rag import rerank as rerank_module

SETTINGS = Settings(_env_file=None)


@pytest.fixture
def fake_encoder(monkeypatch):
    class FakeEncoder:
        loads = 0
        seen = []

        def __init__(self, name, cache_dir, threads):
            time.sleep(0.05)
            type(self).loads += 1

        def embed(self, texts, batch_size):
            self.seen.extend(texts)
            return (np.array([len(t), 0.5]) for t in texts)

        def rerank(self, question, texts, batch_size):
            return (float(t) for t in texts)

    monkeypatch.setattr(embedding, "_models", {})
    monkeypatch.setattr(embedding, "TextEmbedding", FakeEncoder)
    monkeypatch.setattr(rerank_module, "TextCrossEncoder", FakeEncoder)
    return FakeEncoder


def test_model_loads_once_across_threads(fake_encoder):
    def embed(_):
        return embedding.embed_dense(["abc"], "BAAI/bge-small-en-v1.5", SETTINGS, kind="passage")

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(embed, range(8)))
    assert results == [[[3.0, 0.5]]] * 8
    assert fake_encoder.loads == 1


def test_only_bge_queries_get_the_instruction(fake_encoder):
    for model in ("BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2"):
        for kind in ("query", "passage"):
            embedding.embed_dense(["q"], model, SETTINGS, kind=kind)
    assert fake_encoder.seen[0].startswith("Represent this sentence") and fake_encoder.seen[0].endswith("q")
    assert fake_encoder.seen[1:] == ["q", "q", "q"]


def test_rerank_orders_cuts_and_renumbers(fake_encoder):
    candidates = [
        RetrievedChunk(rank=i, score=9, chunk=Chunk(document_id="d", index=i, text=t, start=0, end=1))
        for i, t in enumerate(["1", "3", "2", "3"], start=1)
    ]
    best = rerank_module.rerank("q", candidates, RetrievalConfig(top_k=3, rerank=True), SETTINGS)
    assert [(b.rank, b.score, b.chunk.index) for b in best] == [(1, 3, 2), (2, 3, 4), (3, 2, 3)]
    assert rerank_module.rerank("q", [], RetrievalConfig(), SETTINGS) == []
