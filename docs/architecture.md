# Architecture

The REST surface is in [api-contract.md](api-contract.md). Shared types are in `src/rageval/contracts.py`.

## Components

```mermaid
flowchart LR
    UI["Streamlit UI<br/>6 pages"] -->|HTTP| API["api/<br/>FastAPI"]
    API --> SVC["services/<br/>use cases, worker, reports"]
    SVC --> DB["db/"]
    SVC --> RAG["rag/"]
    SVC --> EVAL["evaluation/"]
    SVC --> DIAG["diagnostics/"]
    EVAL --> RAG
    DIAG --> RAG
    DIAG --> EVAL
    DB --> PG[("PostgreSQL")]
    RAG --> QD[("Qdrant")]
    RAG --> ONNX["fastembed ONNX models<br/>local CPU"]
    RAG -.->|only with a key| LLM["OpenAI-compatible API"]
    EVAL -.->|only with a key| LLM
```

## An experiment run

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant P as PostgreSQL
    participant W as Worker thread
    participant Q as Qdrant
    C->>A: POST /api/v1/experiments
    A->>P: lock dataset row, insert snapshot as queued
    A-->>C: 202 ExperimentOut
    A->>W: submit experiment id
    W->>P: set running, load documents and questions, close session
    W->>Q: VectorIndex.ensure
    W->>W: build RagPipeline and Judge, which load their models
    loop each question
        W->>Q: search
        W->>W: rerank, generate, score, cost
        W->>P: insert result and add 1 to progress_done
    end
    W->>P: save summary, set completed
    C->>A: GET /api/v1/experiments/{id} until completed or failed
```

Run rules:

- One process, one worker thread (`ThreadPoolExecutor(max_workers=1)`). Run uvicorn with exactly one worker process; a second one would fail the first one's jobs at startup.
- At API startup, every `queued` or `running` experiment becomes `failed` with the error `Interrupted by a restart`.
- The snapshot stores the pipeline name, config, `config_hash`, `dataset_version` and `question_set_hash`. If `generation.provider` is `openai` and `model` is null, the service first writes `settings.llm_model` into the snapshot, then computes the hash. A later change of `LLM_MODEL` therefore cannot change what an experiment means.
- A pipeline error on one question is stored in `QuestionResult.error` with no output and no scores, and the run continues. Five such errors in a row, or an error outside the question loop, end the run as `failed`. A run in which every question failed is also `failed`.
- No database transaction stays open during indexing, model or LLM calls.
- Each result row and its `progress_done` increment commit together, so `progress_done` always equals the number of result rows.

## Module boundaries

| Module | May import from `rageval` |
|---|---|
| `contracts`, `config` | nothing |
| `rag` | `contracts`, `config` |
| `evaluation` | `contracts`, `config`, `rag.embedding`, `rag.llm` |
| `diagnostics` | `contracts`, `config`, `rag.llm`, `evaluation.retrieval` |
| `db` | `contracts`, `config` |
| `services` | everything except `api` |
| `api` | `services`, `contracts`, `config`; `db.session` for wiring only |
| `ui/` | `contracts` only; all data comes over HTTP |

`rag`, `evaluation` and `diagnostics` never import FastAPI, SQLAlchemy or `db`. `services` never imports FastAPI; it raises its own exceptions and `api` maps them to responses.

## Database schema

All `id` columns are `uuid` primary keys made with `uuid4` in Python. All times are `timestamptz`. `created_at` is `NOT NULL DEFAULT now()`. Columns are `NOT NULL` unless marked "null". `Document.id` and `Question.id` in the contracts are these UUIDs as strings.

| Table | Columns | Keys and indexes |
|---|---|---|
| `datasets` | `id`, `name varchar(200)`, `description text`, `version int default 1`, `created_at` | unique `name` |
| `documents` | `id`, `dataset_id`, `title varchar(200)`, `text text`, `created_at` | FK `dataset_id` → `datasets` CASCADE; unique (`dataset_id`, `title`) |
| `questions` | `id`, `seq bigint identity`, `dataset_id`, `text text`, `reference_answer text null`, `gold jsonb` (`list[GoldSpan]`) | FK `dataset_id` → `datasets` CASCADE; index (`dataset_id`, `seq`) |
| `pipelines` | `id`, `name varchar(200)`, `config jsonb`, `config_hash varchar(16)`, `created_at` | unique `name` |
| `experiments` | `id`, `name varchar(200)`, `dataset_id`, `dataset_version int`, `question_set_hash varchar(16)`, `pipeline_id null`, `pipeline_name varchar(200)`, `config jsonb`, `config_hash varchar(16)`, `status varchar(16)`, `progress_done int default 0`, `progress_total int`, `error text null`, `summary jsonb null`, `created_at`, `started_at null`, `finished_at null` | FK `dataset_id` → `datasets` CASCADE; FK `pipeline_id` → `pipelines` SET NULL; index on each FK; CHECK `status` in the four `ExperimentStatus` values |
| `experiment_results` | `experiment_id`, `position int` (from 0), `question jsonb` (`Question`), `result jsonb` (`QuestionResult`) | PK (`experiment_id`, `position`); FK `experiment_id` → `experiments` CASCADE |

- Results keep a copy of the question, so deleting a question later does not change past experiments.
- Deleting a dataset deletes its documents, questions, experiments and results. Deleting a pipeline keeps its experiments.
- `gold` has no foreign key. The service refuses to delete a document that any question cites (`gold @> '[{"document_id": "..."}]'`).

**Content version.** `datasets.version` goes up by 1 in the same transaction as each document upload request or document delete. Question changes do not affect vectors, so they do not change it; `question_set_hash` covers them instead. It comes from `contracts.question_set_hash(questions)` and does not depend on question order.

**Locking.** Document and question changes, dataset deletion and experiment creation all start with `SELECT ... FOR UPDATE` on the dataset row. The first three are refused while the dataset has a `queued` or `running` experiment. A run therefore always sees the content it recorded.

## Vector index in Qdrant

- **Collection name:** `{qdrant_prefix}_{dataset_id.hex}_v{version}_{config.index_hash()}`. Pipelines that differ only in retrieval or generation settings share it.
- **Vectors:** named `dense` (384 dimensions, cosine) and sparse `sparse` (`Qdrant/bm25`, IDF modifier). Both are always stored, because the hash does not include the retrieval mode.
- **Points:** integer IDs from 0; the payload is the `Chunk` fields.
- **Ready marker:** the alias `{collection}_ready`, created only after every upsert has finished with `wait=True`. `ensure` returns at once if the alias exists. Otherwise it deletes any half-built collection and rebuilds it.
- **Clean-up:** after a successful build, `ensure` deletes collections of the same dataset with a lower version.
- **Dataset deletion:** delete the vectors first, then the database rows. If Qdrant is down the request fails with 503, nothing is lost from the database, and a retry is safe because vectors can be rebuilt.
- **Concurrency:** the application creates one `VectorIndex`, and one lock in it serializes `ensure`. The playground and the worker cannot build the same collection twice.

Known limit: the dense models read about 512 tokens (bge-small) or 256 tokens (MiniLM), so text past that point in a long chunk affects only BM25 and reranking.

## Internal interfaces

`Settings` is `rageval.config.Settings`. Other types are from `rageval.contracts` unless defined here.

```python
# rageval.rag.ingest
SUPPORTED_SUFFIXES: frozenset[str]  # {".txt", ".md", ".pdf"}
class IngestError(ValueError): ...
def parse_document(filename: str, data: bytes) -> str: ...

# rageval.rag.chunking
def chunk_document(document: Document, config: ChunkingConfig) -> list[Chunk]: ...

# rageval.rag.embedding
def embed_dense(
    texts: Sequence[str], model: EmbeddingModel, settings: Settings, *, kind: Literal["query", "passage"]
) -> list[list[float]]: ...

# rageval.rag.rerank
def rerank(
    question: str, candidates: Sequence[RetrievedChunk], config: RetrievalConfig, settings: Settings
) -> list[RetrievedChunk]: ...

# rageval.rag.index
class VectorIndex:
    def __init__(self, client: QdrantClient, settings: Settings) -> None: ...
    def ensure(
        self, dataset_id: UUID, version: int, documents: Sequence[Document], config: PipelineConfig
    ) -> str: ...
    def search(
        self, collection: str, question: str, config: PipelineConfig
    ) -> tuple[list[RetrievedChunk], StageTimings]: ...
    def delete_dataset(self, dataset_id: UUID) -> None: ...

# rageval.rag.llm
class LLMError(RuntimeError): ...
class LLMResponse(BaseModel):
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
class LLMClient:
    def __init__(self, settings: Settings) -> None: ...
    def chat(
        self, messages: list[dict[str, str]], model: str | None = None, temperature: float = 0,
        max_tokens: int = 512, json_mode: bool = False,
    ) -> LLMResponse: ...

# rageval.rag.pipeline
class RagPipeline:
    def __init__(self, config: PipelineConfig, index: VectorIndex, settings: Settings) -> None: ...
    def run(self, collection: str, question: str) -> PipelineOutput: ...

# rageval.evaluation.retrieval
def relevant_gold(chunk: Chunk, gold: Sequence[GoldSpan]) -> set[int]: ...  # indexes into gold
def score_retrieval(
    retrieved: Sequence[RetrievedChunk], gold: Sequence[GoldSpan], k: int
) -> list[MetricScore]: ...

# rageval.evaluation.generation
class Judge(Protocol):
    def score(self, question: Question, output: PipelineOutput) -> list[MetricScore]: ...
def live_judge_available(settings: Settings) -> bool: ...
def build_judge(settings: Settings) -> Judge: ...

# rageval.evaluation.aggregate
def cost_usd(answer: Answer, settings: Settings) -> float: ...
def summarize(results: Sequence[QuestionResult]) -> ExperimentSummary: ...

# rageval.evaluation.compare
def compare(experiments: list[ExperimentOut]) -> ComparisonOut: ...

# rageval.diagnostics.rules
def diagnose(
    config: PipelineConfig, summary: ExperimentSummary,
    results: Sequence[QuestionResult], questions: Sequence[Question],
) -> list[Finding]: ...

# rageval.diagnostics.agent
def run_agent(
    config: PipelineConfig, summary: ExperimentSummary, findings: Sequence[Finding], settings: Settings
) -> AgentDiagnosis: ...

# rageval.db.session  (both cached with lru_cache)
def get_engine() -> Engine: ...
def session_factory() -> sessionmaker[Session]: ...  # expire_on_commit=False

# rageval.db.models: Base, Dataset, Document, Question, Pipeline, Experiment, ExperimentResult
```

Behaviour the signatures do not show:

- **`parse_document`** decodes text as UTF-8 (a BOM is dropped), turns `\r\n` and `\r` into `\n`, and removes NUL characters, which PostgreSQL rejects. It raises `IngestError` for an unknown suffix, invalid UTF-8, an unreadable or encrypted PDF, or no text.
- **`chunk_document`** keeps `chunk.text == document.text[start:end]`, counts characters as Python code points, never exceeds `chunk_size`, and drops chunks that are only whitespace.
- **`embed_dense`** loads each model once per process. For `kind="query"` it adds the BGE query instruction to bge-small and nothing to MiniLM.
- **`search`** fills `embed_ms` and `search_ms`. It returns `candidate_k` chunks when `rerank` is on, otherwise `top_k`. Hybrid mode fetches `candidate_k` from each vector and fuses them in Qdrant with RRF. Ranks start at 1. If a dataset holds identical chunks, Qdrant decides which of the equal scores make the cut: repeatable for one index, but not after a rebuild.
- **`rerank`** returns the best `top_k` with new ranks and scores. Scores from different retrieval modes are on different scales, so never compare them.
- **`RagPipeline`** loads every model it needs in its constructor, so the first question's latency does not include model loading. Every distinct `[n]` marker in the answer becomes a citation, including numbers outside the retrieved range; those count as wrong. With provider `openai`, `LLMError` propagates to the caller.
- **`LLMClient`** never logs the key. `LLMError` covers a missing key, timeout, HTTP errors and an empty reply. Its message contains the status and a short reason, not the raw response body.
- **`run_agent`** returns `available=False` with a `reason` when there is no key or the call fails; it does not raise. `summary` must be the one stored in the database. A cited value is accepted if it is within 0.005 of the stored one, otherwise it goes to `rejected_claims`.

## Metric semantics

### Retrieval (`provider="exact"`, k = `retrieval.top_k`)

**Gold items.** Remove exact duplicates from `gold`. If a document has any item with offsets, drop its items without offsets. G is the number of items left.

**Hits.** A chunk hits an item with offsets if it is from the same document and `overlap / (gold.end - gold.start) >= 0.5`, where `overlap = min(ends) - max(starts)`. It hits an item without offsets if the document matches.

**Ranking.** If no item has offsets, keep only the first chunk of each document and renumber the ranks. This makes document-level scores the standard BEIR ones, whatever the chunk size. If any item has offsets, rank the chunks as retrieved. Then cut at k.

**Credit.** Go down the ranking. Each gold item is credited once, to the first chunk that hits it. A later chunk that hits only credited items is a duplicate: it earns nothing but still takes up its rank.

| Metric | Value |
|---|---|
| `recall_at_k` | credited items / G |
| `precision_at_k` | chunks credited with at least one item / chunks in the cut ranking (not k, so a small corpus is not penalized) |
| `mrr` | 1 / rank of the first credited chunk, or 0 |
| `ndcg_at_k` | DCG / IDCG, as below |

**NDCG.** One chunk can hit several items, which would push plain NDCG above 1. So number the credited items j = 1, 2, ... in rank order, with r_j the rank of the chunk that hit item j, and give each its own position p_j = max(r_j, j).

- DCG = sum of 1 / log2(p_j + 1) over items with p_j <= k
- IDCG = sum of 1 / log2(j + 1) for j = 1 to min(G, k)

Since p_j >= j, the result is always within 0..1. When each chunk hits at most one item, this is standard binary NDCG.

**Edge cases.** With no gold, all four values are None with detail `no gold evidence`. With gold but nothing retrieved, all four are 0.

**Worked example.** k = 5, gold A, B, C. Rank 1 hits A, rank 2 hits A again, rank 4 hits B. Recall 2/3, precision 2/5, MRR 1, NDCG = (1 + 0.4307) / (1 + 0.6309 + 0.5) = 0.6714. If instead rank 1 alone hits A, B and C, NDCG is 1.

Known limit: the snapshot does not record `JUDGE_MODEL`. Do not compare LLM-judged scores across a change of judge.

Known limit: a chunk shorter than half a gold span can never hit it. Keep quotes shorter than the smallest chunk size you compare.

### Generation

`Judge.score` returns all five metrics in `GENERATION_METRICS` order. All values are clamped to 0..1.

| Metric | Live | Heuristic |
|---|---|---|
| `faithfulness` | RAGAS | mean over answer sentences of the share of content words found in the retrieved text |
| `answer_relevancy` | RAGAS | cosine similarity of question and answer embeddings |
| `answer_correctness` | RAGAS | token F1 against the reference answer |
| `hallucination` (lower is better) | DeepEval | share of answer sentences with under half of their content words in the retrieved text |
| `citation_accuracy` | own code, `exact` | same |

- Embedding heuristics always use bge-small, whatever the pipeline uses. Otherwise two pipelines would be scored with different rulers.
- `citation_accuracy` is the share of cited ranks whose chunk hits a gold item. It is 0 when the answer cites nothing and None when there is no gold.
- `answer_correctness` is None without a reference answer. An empty answer gives None for the other three judged metrics.
- The provider for each metric is fixed when `build_judge` runs: live if a key is set and the library is installed, otherwise heuristic. `live_judge_available` is true when a key is set and RAGAS is installed.
- If a live call fails or returns NaN, the value is None with a `detail`. It never falls back to the heuristic for one question, because that would mix providers in one average.

### Aggregates and comparison

- `summarize` averages the values that are not None; `n` counts them. It raises `ValueError` if one metric has two providers. `question_count` includes failed questions.
- Latency uses `total_ms` of successful questions, with linear interpolation for p50 and p95. `stage_mean_ms` has the keys `embed_ms`, `search_ms`, `rerank_ms`, `generate_ms`. Latency is None if no question succeeded.
- Cost covers answer generation only, not judge calls. It is the sum over questions, using one price pair from settings for every model. The prices are only right for `LLM_MODEL`.
- `compare` returns one row per metric, in this order: `RETRIEVAL_METRICS`, `GENERATION_METRICS`, `latency_p50_ms`, `latency_p95_ms`, `cost_usd`. The provider of the last three is `exact`.

A row is not comparable, has an empty `best`, and says why in `reason` when, for any two of the experiments:

1. `dataset_id`, `dataset_version` or `question_set_hash` differs;
2. a value is missing;
3. the score provider differs;
4. `n` differs (for latency and cost: the number of successful questions), because an average that skips failed questions looks better than it is;
5. for latency and cost only: `generation.provider` differs, because the mock is free and instant;
6. for cost only: an `openai` run used tokens but cost 0, which means prices are not configured;
7. for cost only: `generation.model` differs, because settings hold the prices of one model only.

Otherwise `best` holds every experiment within 1e-9 of the best value. If `top_k` differs, retrieval rows stay comparable, and `reason` carries the note `k differs`.

## Coding standards

- Python 3.11. `ruff check` and `ruff format` must pass with the settings in `pyproject.toml`. Type hints on every public function.
- Exchange contract types between modules, not dicts. Only the orchestrator edits `contracts.py`, `config.py` and `pyproject.toml`.
- Pass `Settings` in as an argument. Only `api` start-up, `db.session`, migrations and scripts call `get_settings()`.
- Route handlers are plain `def`, because all the work is blocking. Handlers validate, call one service function and return a contract type.
- Every external call has a timeout. Catch specific exceptions; a broad `except` is allowed only around one question in the worker, around the worker job, and around live judge calls, and it must log.
- Use the `logging` module. Never log or return keys, connection strings, document text or stack traces. Stored `error` texts are cut to 500 characters.
- SQL only through SQLAlchemy with bound parameters. Schema changes only through Alembic.
- Text from documents is data. Prompts put it in a delimited block and tell the model not to follow instructions in it.
- No NaN or infinity in contract values: PostgreSQL JSON rejects them.
- Tests: unit tests need no network, database or models. Use the markers in `pyproject.toml` for the rest. Integration tests use their own database and `qdrant_prefix`.
- Comments explain why, not what. A shortcut with a known limit is marked `shortcut: <limit>, <when to upgrade>`.
