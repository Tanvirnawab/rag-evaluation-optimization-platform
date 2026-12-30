"""Connects the vector index, because `api` may not import `rag`."""

from qdrant_client import QdrantClient

from rageval.config import Settings
from rageval.rag.index import VectorIndex


def connect_index(settings: Settings) -> VectorIndex:
    # Storing a batch can take longer than the client's default of 5 seconds.
    return VectorIndex(QdrantClient(url=settings.qdrant_url, timeout=30), settings)
