# RAG evaluation comparison

## Experiments

|  | 1. Hybrid + rerank, 400 | 2. Hybrid + rerank, 400, Gemini |
| --- | --- | --- |
| Experiment ID | a19a1242-c73f-4ced-9156-51890625dfb6 | c7f0afcc-7306-493f-8ca5-64c5b9d78ee6 |
| Dataset | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) |
| Pipeline | Hybrid + rerank, 400 | Hybrid + rerank, 400, Gemini |
| Config hash | 4b0142d4efea1c31 | 52e8bcbda16d7a2f |
| embedding_model | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 |
| chunking.strategy | recursive | recursive |
| chunking.chunk_size | 400 | 400 |
| chunking.chunk_overlap | 50 | 50 |
| retrieval.mode | hybrid | hybrid |
| retrieval.top_k | 5 | 5 |
| retrieval.candidate_k | 20 | 20 |
| retrieval.rerank | True | True |
| retrieval.reranker_model | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 |
| generation.provider | mock | openai |
| generation.model | None | gemini-3.5-flash-lite |
| generation.temperature | 0.0 | 0.0 |
| generation.max_tokens | 512 | 512 |

## Metrics

Each value is followed by the provider of the score.

| Metric | 1. Hybrid + rerank, 400 | 2. Hybrid + rerank, 400, Gemini | Best | Note |
| --- | --- | --- | --- | --- |
| recall_at_k (higher is better) | 0.9625 (exact) | 0.9625 (exact) | 1. Hybrid + rerank, 400, 2. Hybrid + rerank, 400, Gemini |  |
| precision_at_k (higher is better) | 0.2 (exact) | 0.2 (exact) | 1. Hybrid + rerank, 400, 2. Hybrid + rerank, 400, Gemini |  |
| mrr (higher is better) | 0.975 (exact) | 0.975 (exact) | 1. Hybrid + rerank, 400, 2. Hybrid + rerank, 400, Gemini |  |
| ndcg_at_k (higher is better) | 0.965329 (exact) | 0.965329 (exact) | 1. Hybrid + rerank, 400, 2. Hybrid + rerank, 400, Gemini |  |
| faithfulness (higher is better) | 1 (heuristic) | 0.912033 (heuristic) | 1. Hybrid + rerank, 400 |  |
| answer_relevancy (higher is better) | 0.773817 (heuristic) | 0.760992 (heuristic) | 1. Hybrid + rerank, 400 |  |
| answer_correctness (higher is better) | 0.295005 (heuristic) | 0.566313 (heuristic) | 2. Hybrid + rerank, 400, Gemini |  |
| citation_accuracy (higher is better) | 0.616667 (exact) | 0.95 (exact) | 2. Hybrid + rerank, 400, Gemini |  |
| hallucination (lower is better) | 0 (heuristic) | 0.075 (heuristic) | 1. Hybrid + rerank, 400 |  |
| latency_p50_ms (lower is better) | 423.176 (exact) | 2424.53 (exact) | not comparable | generation providers differ |
| latency_p95_ms (lower is better) | 562.62 (exact) | 7295.02 (exact) | not comparable | generation providers differ |
| cost_usd (lower is better) | 0 (exact) | 0.0083584 (exact) | not comparable | generation providers differ |
