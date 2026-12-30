# RAG evaluation comparison

## Experiments

|  | 1. One tiny chunk | 2. Dense, 800 | 3. Dense, 400 | 4. Hybrid, 400 | 5. Hybrid + rerank, 400 |
| --- | --- | --- | --- | --- | --- |
| Experiment ID | 83cb6ae9-9f4f-482e-9252-bb5a35404272 | 8f2cf21c-86a3-443d-af83-daff60596a9c | b3d07676-d0fb-415f-94b9-0b0801bb5276 | d56cb121-d608-4179-a858-bb0e490846a0 | 291884a6-6eb6-4880-9cca-e86d960c4e5a |
| Dataset | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) |
| Pipeline | One tiny chunk | Dense, 800 | Dense, 400 | Hybrid, 400 | Hybrid + rerank, 400 |
| Config hash | 9963b476156ac3cb | 38db941d945c3dde | 88c4c5eed1aabfcb | 3ae18553d933d91c | 4b0142d4efea1c31 |
| embedding_model | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 |
| chunking.strategy | fixed | recursive | recursive | recursive | recursive |
| chunking.chunk_size | 100 | 800 | 400 | 400 | 400 |
| chunking.chunk_overlap | 0 | 100 | 50 | 50 | 50 |
| retrieval.mode | dense | dense | dense | hybrid | hybrid |
| retrieval.top_k | 1 | 5 | 5 | 5 | 5 |
| retrieval.candidate_k | 20 | 20 | 20 | 20 | 20 |
| retrieval.rerank | False | False | False | False | True |
| retrieval.reranker_model | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 |
| generation.provider | mock | mock | mock | mock | mock |
| generation.model | None | None | None | None | None |
| generation.temperature | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| generation.max_tokens | 512 | 512 | 512 | 512 | 512 |

## Metrics

Each value is followed by the provider of the score.

| Metric | 1. One tiny chunk | 2. Dense, 800 | 3. Dense, 400 | 4. Hybrid, 400 | 5. Hybrid + rerank, 400 | Best | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| recall_at_k (higher is better) | 0.7625 (exact) | 0.9625 (exact) | 0.9875 (exact) | 1 (exact) | 0.9625 (exact) | 4. Hybrid, 400 | k differs |
| precision_at_k (higher is better) | 0.775 (exact) | 0.2 (exact) | 0.205 (exact) | 0.21 (exact) | 0.2 (exact) | 1. One tiny chunk | k differs |
| mrr (higher is better) | 0.775 (exact) | 0.900833 (exact) | 0.896667 (exact) | 0.902083 (exact) | 0.975 (exact) | 5. Hybrid + rerank, 400 | k differs |
| ndcg_at_k (higher is better) | 0.775 (exact) | 0.90982 (exact) | 0.910023 (exact) | 0.924064 (exact) | 0.965329 (exact) | 5. Hybrid + rerank, 400 | k differs |
| faithfulness (higher is better) | 0.975 (heuristic) | 0.975 (heuristic) | 1 (heuristic) | 1 (heuristic) | 1 (heuristic) | 3. Dense, 400, 4. Hybrid, 400, 5. Hybrid + rerank, 400 |  |
| answer_relevancy (higher is better) | 0.731042 (heuristic) | 0.771216 (heuristic) | 0.773788 (heuristic) | 0.772098 (heuristic) | 0.773817 (heuristic) | 5. Hybrid + rerank, 400 |  |
| answer_correctness (higher is better) | 0.383484 (heuristic) | 0.281752 (heuristic) | 0.293265 (heuristic) | 0.290731 (heuristic) | 0.295005 (heuristic) | 1. One tiny chunk |  |
| citation_accuracy (higher is better) | 0.75 (exact) | 0.725 (exact) | 0.616667 (exact) | 0.566667 (exact) | 0.616667 (exact) | 1. One tiny chunk |  |
| hallucination (lower is better) | 0.025 (heuristic) | 0.025 (heuristic) | 0 (heuristic) | 0 (heuristic) | 0 (heuristic) | 3. Dense, 400, 4. Hybrid, 400, 5. Hybrid + rerank, 400 |  |
| latency_p50_ms (lower is better) | 21.4256 (exact) | 16.2567 (exact) | 14.7399 (exact) | 15.5978 (exact) | 487.51 (exact) | 3. Dense, 400 |  |
| latency_p95_ms (lower is better) | 49.1897 (exact) | 30.6814 (exact) | 24.6813 (exact) | 19.4276 (exact) | 1270.16 (exact) | 4. Hybrid, 400 |  |
| cost_usd (lower is better) | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) | 1. One tiny chunk, 2. Dense, 800, 3. Dense, 400, 4. Hybrid, 400, 5. Hybrid + rerank, 400 |  |
