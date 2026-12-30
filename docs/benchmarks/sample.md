# RAG evaluation comparison

## Experiments

|  | 1. One tiny chunk | 2. Dense, 800 | 3. Dense, 400 | 4. Hybrid, 400 | 5. Hybrid + rerank, 400 | 6. Hybrid, sentences 800 |
| --- | --- | --- | --- | --- | --- | --- |
| Experiment ID | adde00c3-741c-4844-896c-3e0e0fb38d4a | ab7654c1-e18b-4969-b250-3f1e2102ffcc | 49a4d1f3-970a-4b1a-8dc7-aec686712830 | b871d184-1be9-4bc0-b0d1-4b8c216707b7 | c57cccbf-419e-44ce-a79f-a05ee68b57b8 | 5ea1bb22-6d36-48b6-99ee-1b082039f9c4 |
| Dataset | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) | Halden Robotics (sample) (version 1) |
| Pipeline | One tiny chunk | Dense, 800 | Dense, 400 | Hybrid, 400 | Hybrid + rerank, 400 | Hybrid, sentences 800 |
| Config hash | 9963b476156ac3cb | 38db941d945c3dde | 88c4c5eed1aabfcb | 3ae18553d933d91c | 4b0142d4efea1c31 | 442c30d51b776705 |
| embedding_model | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 |
| chunking.strategy | fixed | recursive | recursive | recursive | recursive | sentence |
| chunking.chunk_size | 100 | 800 | 400 | 400 | 400 | 800 |
| chunking.chunk_overlap | 0 | 100 | 50 | 50 | 50 | 100 |
| retrieval.mode | dense | dense | dense | hybrid | hybrid | hybrid |
| retrieval.top_k | 1 | 5 | 5 | 5 | 5 | 5 |
| retrieval.candidate_k | 20 | 20 | 20 | 20 | 20 | 20 |
| retrieval.rerank | False | False | False | False | True | False |
| retrieval.reranker_model | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 | Xenova/ms-marco-MiniLM-L-6-v2 |
| generation.provider | mock | mock | mock | mock | mock | mock |
| generation.model | None | None | None | None | None | None |
| generation.temperature | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| generation.max_tokens | 512 | 512 | 512 | 512 | 512 | 512 |

## Metrics

Each value is followed by the provider of the score.

| Metric | 1. One tiny chunk | 2. Dense, 800 | 3. Dense, 400 | 4. Hybrid, 400 | 5. Hybrid + rerank, 400 | 6. Hybrid, sentences 800 | Best | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recall_at_k (higher is better) | 0.7625 (exact) | 0.9625 (exact) | 0.9875 (exact) | 1 (exact) | 0.9625 (exact) | 1 (exact) | 4. Hybrid, 400, 6. Hybrid, sentences 800 | k differs |
| precision_at_k (higher is better) | 0.775 (exact) | 0.2 (exact) | 0.205 (exact) | 0.21 (exact) | 0.2 (exact) | 0.21 (exact) | 1. One tiny chunk | k differs |
| mrr (higher is better) | 0.775 (exact) | 0.900833 (exact) | 0.896667 (exact) | 0.902083 (exact) | 0.975 (exact) | 0.970833 (exact) | 5. Hybrid + rerank, 400 | k differs |
| ndcg_at_k (higher is better) | 0.775 (exact) | 0.90982 (exact) | 0.910023 (exact) | 0.924064 (exact) | 0.965329 (exact) | 0.978273 (exact) | 6. Hybrid, sentences 800 | k differs |
| faithfulness (higher is better) | 1 (heuristic) | 1 (heuristic) | 1 (heuristic) | 1 (heuristic) | 1 (heuristic) | 1 (heuristic) | 1. One tiny chunk, 2. Dense, 800, 3. Dense, 400, 4. Hybrid, 400, 5. Hybrid + rerank, 400, 6. Hybrid, sentences 800 |  |
| answer_relevancy (higher is better) | 0.731042 (heuristic) | 0.771216 (heuristic) | 0.773788 (heuristic) | 0.772098 (heuristic) | 0.773817 (heuristic) | 0.769074 (heuristic) | 5. Hybrid + rerank, 400 |  |
| answer_correctness (higher is better) | 0.383484 (heuristic) | 0.281752 (heuristic) | 0.293265 (heuristic) | 0.290731 (heuristic) | 0.295005 (heuristic) | 0.284143 (heuristic) | 1. One tiny chunk |  |
| citation_accuracy (higher is better) | 0.75 (exact) | 0.725 (exact) | 0.616667 (exact) | 0.566667 (exact) | 0.616667 (exact) | 0.741667 (exact) | 1. One tiny chunk |  |
| hallucination (lower is better) | 0 (heuristic) | 0 (heuristic) | 0 (heuristic) | 0 (heuristic) | 0 (heuristic) | 0 (heuristic) | 1. One tiny chunk, 2. Dense, 800, 3. Dense, 400, 4. Hybrid, 400, 5. Hybrid + rerank, 400, 6. Hybrid, sentences 800 |  |
| latency_p50_ms (lower is better) | 12.3462 (exact) | 14.0104 (exact) | 13.6256 (exact) | 15.0223 (exact) | 370.967 (exact) | 15.8032 (exact) | 1. One tiny chunk |  |
| latency_p95_ms (lower is better) | 22.0047 (exact) | 19.5275 (exact) | 19.1205 (exact) | 21.0615 (exact) | 476.352 (exact) | 27.7112 (exact) | 3. Dense, 400 |  |
| cost_usd (lower is better) | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) | 0 (exact) | 1. One tiny chunk, 2. Dense, 800, 3. Dense, 400, 4. Hybrid, 400, 5. Hybrid + rerank, 400, 6. Hybrid, sentences 800 |  |
