import logging
import threading
from collections.abc import Sequence
from time import perf_counter
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    Distance,
    Fusion,
    FusionQuery,
    Modifier,
    PointStruct,
    Prefetch,
    SparseVectorParams,
    VectorParams,
)

from rageval.config import Settings
from rageval.contracts import Chunk, Document, PipelineConfig, RetrievedChunk, StageTimings
from rageval.rag.chunking import chunk_document
from rageval.rag.embedding import DENSE_DIM, embed_dense, embed_sparse

logger = logging.getLogger(__name__)

UPSERT_SIZE = 64


class VectorIndex:
    def __init__(self, client: QdrantClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings
        self._lock = threading.Lock()

    def ensure(
        self, dataset_id: UUID, version: int, documents: Sequence[Document], config: PipelineConfig
    ) -> str:
        name = f"{self._dataset_prefix(dataset_id)}{version}_{config.index_hash()}"
        # Checked before the lock too, so a ready collection never waits for another one's build.
        if self._is_ready(name):
            return name
        with self._lock:
            if not self._is_ready(name):
                self._build(name, documents, config)
                self._delete_older(dataset_id, version)
        return name

    def search(
        self, collection: str, question: str, config: PipelineConfig
    ) -> tuple[list[RetrievedChunk], StageTimings]:
        retrieval = config.retrieval
        limit = retrieval.candidate_k if retrieval.rerank else retrieval.top_k
        started = perf_counter()
        dense = embed_dense([question], config.embedding_model, self._settings, kind="query")[0]
        if retrieval.mode == "hybrid":
            sparse = embed_sparse([question], self._settings, kind="query")[0]
            embedded = perf_counter()
            response = self._client.query_points(
                collection,
                prefetch=[
                    Prefetch(query=dense, using="dense", limit=retrieval.candidate_k),
                    Prefetch(query=sparse, using="sparse", limit=retrieval.candidate_k),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                # RRF gives many equal scores. Fetch the whole pool and break ties by ID below,
                # otherwise the same question could return different chunks.
                limit=2 * retrieval.candidate_k,
            )
        else:
            embedded = perf_counter()
            response = self._client.query_points(collection, query=dense, using="dense", limit=limit)
        points = sorted(response.points, key=lambda point: (-point.score, point.id))[:limit]
        searched = perf_counter()
        chunks = [
            RetrievedChunk(rank=rank, score=point.score, chunk=Chunk.model_validate(point.payload))
            for rank, point in enumerate(points, start=1)
        ]
        return chunks, StageTimings(
            embed_ms=(embedded - started) * 1000, search_ms=(searched - embedded) * 1000
        )

    def delete_dataset(self, dataset_id: UUID) -> None:
        with self._lock:
            for name in self._collections(dataset_id):
                self._client.delete_collection(name)

    def _dataset_prefix(self, dataset_id: UUID) -> str:
        return f"{self._settings.qdrant_prefix}_{dataset_id.hex}_v"

    def _collections(self, dataset_id: UUID) -> list[str]:
        prefix = self._dataset_prefix(dataset_id)
        return [c.name for c in self._client.get_collections().collections if c.name.startswith(prefix)]

    def _is_ready(self, name: str) -> bool:
        return any(alias.alias_name == f"{name}_ready" for alias in self._client.get_aliases().aliases)

    def _build(self, name: str, documents: Sequence[Document], config: PipelineConfig) -> None:
        started = perf_counter()
        if self._client.collection_exists(name):
            self._client.delete_collection(name)
        self._client.create_collection(
            name,
            vectors_config={"dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
        )
        chunks = [chunk for document in documents for chunk in chunk_document(document, config.chunking)]
        for offset in range(0, len(chunks), UPSERT_SIZE):
            batch = chunks[offset : offset + UPSERT_SIZE]
            texts = [chunk.text for chunk in batch]
            dense = embed_dense(texts, config.embedding_model, self._settings, kind="passage")
            sparse = embed_sparse(texts, self._settings, kind="passage")
            points = [
                PointStruct(
                    id=offset + i, vector={"dense": dense[i], "sparse": sparse[i]}, payload=chunk.model_dump()
                )
                for i, chunk in enumerate(batch)
            ]
            self._client.upsert(name, points, wait=True)
        alias = CreateAlias(collection_name=name, alias_name=f"{name}_ready")
        self._client.update_collection_aliases([CreateAliasOperation(create_alias=alias)])
        logger.info("Indexed %d chunks into %s in %.1f s", len(chunks), name, perf_counter() - started)

    def _delete_older(self, dataset_id: UUID, version: int) -> None:
        prefix = self._dataset_prefix(dataset_id)
        for name in self._collections(dataset_id):
            if int(name.removeprefix(prefix).split("_")[0]) < version:
                self._client.delete_collection(name)
