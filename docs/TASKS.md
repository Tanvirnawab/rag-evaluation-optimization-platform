# Task tracker

A row is `done` only after its check has run and passed on merged code.

| Phase | Requirement | Owner | Status | Check |
|---|---|---|---|---|
| 1 | Architecture, contracts, coding standards | Architecture | done | `tests/unit/test_contracts.py`, `tests/unit/test_sample_data.py` |
| 1 | PostgreSQL schema and migrations | Infrastructure | done | `tests/integration/test_db_*.py` |
| 1 | Docker Compose, health checks, persistence | Infrastructure | done | Stack healthy; all data identical after `docker compose down` and `up -d` |
| 2 | Document ingestion (TXT, MD, PDF) | RAG Pipeline | done | `tests/unit/test_rag_ingest.py` |
| 2 | Dataset, document and question API | Backend | done | `tests/integration/test_api_content.py` |
| 3 | Chunking: fixed, recursive, sentence | RAG Pipeline | done | `tests/unit/test_rag_chunking.py` |
| 3 | Embeddings and Qdrant index | RAG Pipeline | done | `tests/integration/test_rag_retrieval.py` |
| 3 | Dense, hybrid and reranked retrieval | RAG Pipeline | done | `tests/integration/test_rag_retrieval.py` |
| 3 | Generation: mock and OpenAI-compatible | RAG Pipeline | done | `tests/unit/test_rag_pipeline.py`, `tests/unit/test_rag_llm.py`; live run: `docs/benchmarks/sample-gemini-judged-tuned.json` |
| 4 | Recall@K, Precision@K, MRR, NDCG | Evaluation | done | `tests/unit/test_eval_retrieval.py` |
| 5 | RAGAS: faithfulness, relevancy, correctness | Evaluation | done | `tests/integration/test_eval_judges.py` (stub server); live run: `docs/benchmarks/sample-gemini-judged-tuned.json` |
| 5 | DeepEval: hallucination | Evaluation | done | `tests/integration/test_eval_judges.py` (stub server); live run: `docs/benchmarks/sample-gemini-judged-tuned.json` |
| 5 | Heuristic scores for mock mode | Evaluation | done | `tests/unit/test_eval_generation.py` |
| 5 | Citation accuracy | Evaluation | done | `tests/unit/test_eval_generation.py` |
| 5 | Latency and cost | Evaluation | done | `tests/unit/test_eval_aggregate.py` |
| 6 | Experiment runs, progress, restart recovery | Backend | done | `tests/integration/test_api_experiments.py` |
| 7 | Comparison with comparability guards | Backend | done | `tests/unit/test_eval_compare.py`, `tests/integration/test_api_experiments.py` |
| 7 | Report export: Markdown, JSON, CSV | Backend | done | `tests/unit/test_services_reports.py` |
| 8 | Rule-based recommendations with evidence | Optimization | done | `tests/unit/test_diag_rules.py`, `tests/integration/test_diag_pipeline.py` |
| 8 | LLM diagnostic agent with checked claims | Optimization | done | `tests/unit/test_diag_agent.py` (stub server, no live provider) |
| 9 | Dashboard: six pages | Frontend | done | `tests/unit/test_ui_*.py`; all pages opened in a real browser on real data |
| 10 | Integration and end-to-end tests | Testing | done | `tests/integration/`, `tests/e2e/` with `REQUIRE_SERVICES=1` |
| 10 | Real benchmark (SciFact) | Orchestrator | done | `scripts/benchmark_scifact.py`; `docs/benchmarks/scifact.json` |
| 10 | Security and code-quality review | Orchestrator | done | All product code read; secret scan of the history; `pip-audit` (one open Pillow advisory, see `docs/development.md`); API key tested on the running stack |
| 10 | README and documentation | Documentation | done | Commands run as written; results from `docs/benchmarks/` |
| 10 | Fresh clone works; remote matches local | Orchestrator | done | Clone from GitHub: image builds, documented set-up installs, unit tests and lint pass |
