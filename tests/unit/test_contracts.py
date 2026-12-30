import pytest
from pydantic import ValidationError

from rageval.contracts import ChunkingConfig, CompareRequest, GoldSpan, PipelineConfig, RetrievalConfig


def test_index_hash_ignores_settings_that_do_not_change_the_index():
    base = PipelineConfig()
    reranked = PipelineConfig(retrieval=RetrievalConfig(rerank=True))
    rechunked = PipelineConfig(chunking=ChunkingConfig(chunk_size=400))
    assert base.index_hash() == reranked.index_hash() != rechunked.index_hash()
    assert base.config_hash() != reranked.config_hash()


def test_invalid_configs_are_rejected():
    same = "00000000-0000-0000-0000-000000000001"
    for build in (
        lambda: ChunkingConfig(chunk_size=100, chunk_overlap=51),
        lambda: RetrievalConfig(top_k=10, candidate_k=5),
        lambda: GoldSpan(document_id="d", start=1),
        lambda: GoldSpan(document_id="d", start=5, end=5),
        lambda: CompareRequest(experiment_ids=[same, same]),
        lambda: PipelineConfig(unknown=1),
    ):
        with pytest.raises(ValidationError):
            build()
