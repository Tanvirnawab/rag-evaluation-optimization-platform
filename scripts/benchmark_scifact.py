"""Score retrieval on BEIR SciFact and compare dense NDCG@10 with the published value.

Needs Qdrant (`docker compose up -d qdrant`). The first run embeds 5,183 abstracts, which takes
minutes on a CPU. Later runs reuse the vectors.

    python scripts/benchmark_scifact.py
"""

import argparse
import csv
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import httpx
from qdrant_client import QdrantClient

from rageval.config import get_settings
from rageval.contracts import (
    RETRIEVAL_METRICS,
    ChunkingConfig,
    Document,
    GoldSpan,
    PipelineConfig,
    RetrievalConfig,
)
from rageval.evaluation.retrieval import score_retrieval
from rageval.rag.index import VectorIndex
from rageval.rag.rerank import rerank

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".cache" / "scifact"
SOURCE = "https://huggingface.co/datasets/mteb/scifact/resolve/main"
FILES = {"corpus.jsonl": "corpus.jsonl", "queries.jsonl": "queries.jsonl", "test.tsv": "qrels/test.tsv"}
DATASET_ID = UUID("5c1fac70-0000-4000-8000-000000000001")
K = 10
# Model card of BAAI/bge-small-en-v1.5, "MTEB SciFact", ndcg_at_10.
PUBLISHED_DENSE_NDCG_10 = 0.71275

CHUNKING = ChunkingConfig(strategy="fixed", chunk_size=8000, chunk_overlap=0)
CONFIGS = {
    "dense": PipelineConfig(chunking=CHUNKING, retrieval=RetrievalConfig(top_k=K, candidate_k=20)),
    "hybrid": PipelineConfig(
        chunking=CHUNKING, retrieval=RetrievalConfig(mode="hybrid", top_k=K, candidate_k=20)
    ),
    "hybrid + rerank": PipelineConfig(
        chunking=CHUNKING, retrieval=RetrievalConfig(mode="hybrid", top_k=K, candidate_k=20, rerank=True)
    ),
}


def load() -> tuple[list[Document], list[tuple[str, list[GoldSpan]]]]:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        if not (DATA / name).exists():
            response = httpx.get(f"{SOURCE}/{remote}", follow_redirects=True, timeout=120)
            response.raise_for_status()
            (DATA / name).write_bytes(response.content)

    rows = [json.loads(line) for line in (DATA / "corpus.jsonl").read_text("utf-8").splitlines()]
    documents = [Document(id=r["_id"], title=r["title"], text=f"{r['title']} {r['text']}") for r in rows]
    texts = {
        r["_id"]: r["text"] for r in map(json.loads, (DATA / "queries.jsonl").read_text("utf-8").splitlines())
    }
    gold: dict[str, list[GoldSpan]] = {}
    with (DATA / "test.tsv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if int(row["score"]) > 0:
                gold.setdefault(row["query-id"], []).append(GoldSpan(document_id=row["corpus-id"]))
    return documents, [(texts[query_id], spans) for query_id, spans in gold.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "benchmarks" / "scifact.json")
    args = parser.parse_args()

    settings = get_settings()
    documents, queries = load()
    index = VectorIndex(QdrantClient(url=settings.qdrant_url, timeout=120), settings)
    started = time.perf_counter()
    collection = index.ensure(DATASET_ID, 1, documents, CONFIGS["dense"])
    print(f"{len(documents)} documents, {len(queries)} queries, index {time.perf_counter() - started:.0f} s")

    results = {}
    for name, config in CONFIGS.items():
        # Model loading must not count as latency of the first query.
        warm_up, _ = index.search(collection, queries[0][0], config)
        if config.retrieval.rerank:
            rerank(queries[0][0], warm_up, config.retrieval, settings)

        scores: dict[str, list[float]] = {metric: [] for metric in RETRIEVAL_METRICS}
        latencies = []
        for text, gold in queries:
            begin = time.perf_counter()
            retrieved, _ = index.search(collection, text, config)
            if config.retrieval.rerank:
                retrieved = rerank(text, retrieved, config.retrieval, settings)
            latencies.append((time.perf_counter() - begin) * 1000)
            for score in score_retrieval(retrieved, gold, K):
                scores[score.name].append(score.value)
        results[name] = {metric: round(statistics.fmean(values), 4) for metric, values in scores.items()}
        results[name]["latency_p50_ms"] = round(statistics.median(latencies), 1)
        print(f"{name:16}", results[name], flush=True)

    difference = results["dense"]["ndcg_at_k"] - PUBLISHED_DENSE_NDCG_10
    print(f"dense NDCG@{K} minus published: {difference:+.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "BEIR SciFact, test split",
        "documents": len(documents),
        "queries": len(queries),
        "k": K,
        "embedding_model": CONFIGS["dense"].embedding_model,
        "reranker_model": CONFIGS["dense"].retrieval.reranker_model,
        "published_dense_ndcg_at_10": PUBLISHED_DENSE_NDCG_10,
        "results": results,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "platform": f"{platform.system()} {platform.machine()}, CPU, {settings.model_threads} threads",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
