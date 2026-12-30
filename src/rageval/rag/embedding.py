import threading
from collections.abc import Sequence
from typing import Any, Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client.models import SparseVector

from rageval.config import Settings
from rageval.contracts import EmbeddingModel

DENSE_DIM = 384
SPARSE_MODEL = "Qdrant/bm25"
BATCH_SIZE = 16  # Padding makes memory grow with the batch, and the target machine has little of it.
# fastembed's query_embed does not add the instruction bge-small was trained with.
_QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}

_models: dict[str, Any] = {}
_load_lock = threading.Lock()


def load_model(model_class: type, name: str, settings: Settings) -> Any:
    """Return the only instance of a fastembed model in this process."""
    with _load_lock:
        if name not in _models:
            _models[name] = model_class(
                name, cache_dir=str(settings.model_cache_dir), threads=settings.model_threads
            )
        return _models[name]


def embed_dense(
    texts: Sequence[str], model: EmbeddingModel, settings: Settings, *, kind: Literal["query", "passage"]
) -> list[list[float]]:
    prefix = _QUERY_PREFIX.get(model, "") if kind == "query" else ""
    encoder = load_model(TextEmbedding, model, settings)
    return [v.tolist() for v in encoder.embed([prefix + t for t in texts], batch_size=BATCH_SIZE)]


def embed_sparse(
    texts: Sequence[str], settings: Settings, *, kind: Literal["query", "passage"]
) -> list[SparseVector]:
    encoder = load_model(SparseTextEmbedding, SPARSE_MODEL, settings)
    # BM25 weighs terms by frequency in passages, but every query term counts once.
    vectors = encoder.query_embed(list(texts)) if kind == "query" else encoder.embed(list(texts))
    return [SparseVector(indices=v.indices.tolist(), values=v.values.tolist()) for v in vectors]
