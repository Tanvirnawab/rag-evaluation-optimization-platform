from collections.abc import Sequence

from fastembed.rerank.cross_encoder import TextCrossEncoder

from rageval.config import Settings
from rageval.contracts import RetrievalConfig, RetrievedChunk
from rageval.rag.embedding import BATCH_SIZE, load_model


def rerank(
    question: str, candidates: Sequence[RetrievedChunk], config: RetrievalConfig, settings: Settings
) -> list[RetrievedChunk]:
    encoder = load_model(TextCrossEncoder, config.reranker_model, settings)
    if not candidates:
        return []
    scores = encoder.rerank(question, [c.chunk.text for c in candidates], batch_size=BATCH_SIZE)
    best = sorted(zip(scores, candidates, strict=True), key=lambda pair: (-pair[0], pair[1].rank))
    return [
        RetrievedChunk(rank=rank, score=float(score), chunk=candidate.chunk)
        for rank, (score, candidate) in enumerate(best[: config.top_k], start=1)
    ]
