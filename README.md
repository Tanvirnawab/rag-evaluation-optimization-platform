# RAG evaluation and optimization platform

This platform measures how well a retrieval-augmented generation (RAG) pipeline finds evidence and answers questions, and compares pipelines on the same data. It is for engineers who tune chunking, search, reranking or prompts and want numbers instead of impressions.

![Compare page: four pipelines scored on the sample dataset, with the best value per metric starred](docs/images/compare.png)

## What you can do

- Upload documents (TXT, Markdown, PDF) and import questions with known evidence.
- Define pipelines: embedding model, chunking, dense or hybrid search, reranking, and a mock or LLM generator.
- Run every question of a dataset through a pipeline, and score retrieval, answers, citations, latency and cost.
- Compare 2 to 10 experiments. The platform names no winner for a metric when the runs are not comparable.
- Read rule-based findings with their evidence, and turn a suggested change into a new pipeline.
- Export a comparison as Markdown, JSON or CSV.

The dashboard uses a REST API, so you can script all of this. See the [API contract](docs/api-contract.md).

## Screenshots

Every number in these pictures comes from a real run on the sample dataset.

**Experiments.** Scores of one run with Gemini answers, judged by RAGAS and DeepEval. The page names the source of every score.

![Experiments page: retrieval, answer quality, speed and cost of one run](docs/images/experiments.png)

**Diagnostics.** What holds a weak pipeline back, the evidence, and a suggested change.

![Diagnostics page: two high-severity findings with evidence and suggested settings](docs/images/diagnostics.png)

<details>
<summary>Overview, Datasets and Pipelines</summary>

![Overview page: service status, counts and the latest experiments](docs/images/overview.png)

![Datasets page: the sample dataset and its documents](docs/images/datasets.png)

![Pipelines page: saved pipelines and the form to edit one](docs/images/pipelines.png)

</details>

## Quick start

You need Git and Docker with Compose 2.24 or newer. The memory limits of the running services add up to about 3.3 GB.

```sh
git clone https://github.com/Tanvirnawab/rag-evaluation-optimization-platform.git
cd rag-evaluation-optimization-platform
docker compose up -d --build
```

Then open <http://127.0.0.1:8501>. The API is at <http://127.0.0.1:8010>, and its interactive reference is at <http://127.0.0.1:8010/docs>.

What happens on the first run:

1. Docker downloads the PostgreSQL and Qdrant images and builds the application image, which takes about 1.3 GB on disk. Expect several minutes, depending on your connection. Later starts reuse the images.
2. The command returns when the API is healthy and the dashboard has started.
3. The first experiment downloads the local models it needs from Hugging Face. The default pipeline needs about 65 MB. All models together are about 250 MB. A Docker volume keeps them.

If something does not start, see [troubleshooting](docs/deployment.md#troubleshooting).

## Walkthrough with the sample dataset

The sample holds 12 documents of a fictional robotics company and 40 questions with quoted evidence. You need no LLM key.

1. **Load the data.** On **Overview**, choose **Load the sample dataset**.
2. **Create two pipelines.** On **Pipelines**, open **New pipeline**. Name the first one `dense` and keep the defaults. For the second one, `hybrid + rerank`, set **Search mode** to `hybrid` and turn on **Rerank candidates**.
3. **Run two experiments.** On **Experiments**, start one experiment for each pipeline. They run one after the other, and the page shows the progress.
4. **Compare them.** On **Compare**, select both. A star marks the best value of each metric. Download the report if you want to keep it.
5. **Look for causes.** On **Diagnostics**, read the findings, open the affected questions, and create a pipeline from a suggested change. If no rule fires, the page says so.

To use your own data, see [how to write a question file](docs/evaluation.md#write-a-question-file).

## How it works

```mermaid
flowchart LR
    UI["Streamlit dashboard"] -->|HTTP| API["FastAPI service<br/>and one worker thread"]
    API --> PG[("PostgreSQL<br/>documents, questions, results")]
    API --> QD[("Qdrant<br/>vectors")]
    API --> ONNX["Local embedding and<br/>reranking models"]
    API -.->|only with a key| LLM["OpenAI-compatible LLM"]
```

Embedding and reranking run on the CPU inside the API container. [Architecture](docs/architecture.md) describes the modules, the database and the run rules.

## Connect an LLM

Any endpoint that speaks the OpenAI chat completions API can work. Copy `.env.example` to `.env` and set these values:

```sh
LLM_API_KEY=your-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
# USD per million tokens, from your provider's price list
LLM_INPUT_USD_PER_1M=0
LLM_OUTPUT_USD_PER_1M=0
# 1 adds RAGAS and DeepEval, which judge answers with the LLM
INSTALL_JUDGES=1
```

For Google Gemini, these values worked on 2026-12-30:

```sh
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite
LLM_REQUESTS_PER_MINUTE=12
JUDGE_MODEL=gemini-3.1-flash-lite
JUDGE_EMBEDDING_MODEL=gemini-embedding-001
```

Rebuild and restart:

```sh
docker compose up -d --build
```

Then create a pipeline with the generator **OpenAI-compatible LLM**. **Overview** shows whether the LLM and the live judge are active.

Before you start, know that:

- **Data leaves your machine.** The provider receives the questions, the retrieved text, the answers and the reference answers.
- **Free tiers are slow and small.** Keep `LLM_REQUESTS_PER_MINUTE` below your provider's limit, or experiments stop with HTTP 429. The judge needs about 9 requests per question. On 2026-12-30 Gemini's free tier allowed 500 requests per day for `gemini-3.1-flash-lite`, which is enough for one judged run of 40 questions.
- **Judge calls cost money.** With a key and `INSTALL_JUDGES=1`, the LLM judges every experiment, also those with the mock generator. The reported cost covers answer generation only.
- **The dashboard shows costs as `n/a` until you set prices.** The API reports 0. One price pair applies to every model, so it must match `LLM_MODEL`.
- **Two RAGAS metrics need embeddings** from the same endpoint. Set `JUDGE_EMBEDDING_MODEL` if yours has another model name.
- **Some models do not work.** The client sends `max_tokens` and `temperature`, which OpenAI's reasoning models reject.

[Deployment](docs/deployment.md#environment-variables) lists every setting, including a separate judge model and local LLM servers.

## What works without a key

| Part | Without a key |
|---|---|
| Retrieval metrics, citation accuracy, latency | Real measurements |
| Answers | The mock generator quotes sentences from the retrieved text |
| Faithfulness, relevancy, correctness, hallucination | Heuristic: word overlap and embeddings, not a judgement |
| Comparison, reports, rule-based diagnostics | All of it |
| LLM diagnostic agent | Not available |

Do not use mock-mode answer scores to judge answer quality. The mock copies its text from the sources, so its faithfulness is high by design. [Evaluation](docs/evaluation.md#heuristic-and-llm-judged-scores) explains the difference.

## Results

All numbers come from real runs on a laptop CPU. The scripts in `scripts/` reproduce them.

**SciFact (BEIR), 5,183 documents, 300 test queries, k = 10.** The model card of `bge-small-en-v1.5` publishes an NDCG@10 of 0.7128 for this dataset. The dense run gives 0.7127, so the retrieval metrics here agree with an outside reference.

| Pipeline | Recall@10 | MRR | NDCG@10 | Median latency |
|---|---|---|---|---|
| Dense | 0.836 | 0.682 | 0.713 | 25 ms |
| Hybrid | 0.853 | 0.697 | **0.732** | 26 ms |
| Hybrid + rerank | 0.836 | 0.667 | 0.701 | 1,928 ms |

**Bundled sample, 12 documents, 40 questions, k = 5.** Run through the API in Docker.

| Pipeline | Recall@5 | MRR | NDCG@5 | Median latency |
|---|---|---|---|---|
| Dense, chunks of 800 characters | 0.963 | 0.901 | 0.910 | 14 ms |
| Dense, 400 | 0.988 | 0.897 | 0.910 | 14 ms |
| Hybrid, 400 | **1.000** | 0.902 | 0.924 | 15 ms |
| Hybrid + rerank, 400 | 0.963 | **0.975** | 0.965 | 371 ms |
| **Hybrid, sentence chunks of 800** | **1.000** | 0.971 | **0.978** | 16 ms |

The last row is the result of tuning. With chunks of 400 characters, search ranked two passages 4th, and the reranker pushed them out of the top 5. Of 15 settings tried, all nine with chunks of 800 or more characters found all the evidence. With sentence chunks of 800, the reranker added only 0.004 NDCG and made a question about 45 times slower. Gemini then answered both lost questions correctly. The settings were chosen on the same 40 questions, so expect less on other data.

Reranking raises NDCG for small chunks here and lowers it on SciFact. That is why you should measure on your own data. Other programs ran on the laptop at the same time, so read the latencies as rough values.

**A real LLM against the mock.** The same questions and the pipeline "Hybrid + rerank, 400", answered by `gemini-3.5-flash-lite` on 2026-12-30. One run, no failed questions.

| Generator | Answer correctness | Citation accuracy | Faithfulness | Hallucination |
|---|---|---|---|---|
| Mock | 0.295 | 0.617 | 1.000 | 0.000 |
| Gemini | **0.566** | **0.950** | 0.912 | 0.075 |

Citation accuracy is exact. The other three are heuristic. They compare words, so they also mark down an LLM that rightly says the passages do not hold the answer. The mock only quotes, so it cannot score badly on the last two.

**Judged by an LLM, before and after tuning.** Gemini answers scored by RAGAS and DeepEval, with `gemini-3.1-flash-lite` as the judge. One run each:

| Metric | Hybrid + rerank, 400 (2026-12-30) | Hybrid, sentence chunks of 800 (2026-12-31) |
|---|---|---|
| Faithfulness (RAGAS) | 1.000 (38 of 40 questions) | 1.000 (40 of 40) |
| Answer relevancy (RAGAS) | 0.861 (37) | **0.909** (40) |
| Answer correctness (RAGAS) | 0.844 (37) | **0.906** (40) |
| Citation accuracy (exact) | 0.947 (38) | **0.988** (40) |
| Hallucination (DeepEval, lower is better) | 0.011 (36) | **0.000** (40) |

In the first run the connection to Google dropped: two questions have no answer, and four single scores are missing. The second run is complete. It took 37 minutes at 12 requests per minute, and its answers cost $0.013 at list prices, without the judge. On the questions that both runs scored, correctness rose from 0.844 to 0.903 and relevancy from 0.861 to 0.910. The two questions whose evidence the first pipeline missed explain nearly all of the relevancy gain and about 70% of the correctness gain: their correctness rose from 0.16 and 0.19 to 0.93 and 0.97. Other questions moved both ways, by up to 0.50, although their evidence was found in both runs.

Read these scores with care. The sample is small and easy, the settings were tuned on the same questions, and the judge comes from the same model family as the generator. The judge can also be harsh: "No, the H200 must not be hosed down" is correct, but it got only 0.57 for correctness. The reference answer also names the IP54 rating. Do not compare these scores with the heuristic ones above, because they measure different things.

The full reports are in [docs/benchmarks](docs/benchmarks).

## Limits

- Experiments run one at a time, in one API process.
- The dashboard has no login and there are no user accounts. All ports listen on `127.0.0.1` only. Read [how to expose it safely](docs/deployment.md#expose-it-beyond-localhost) before you change that.
- Both embedding models are made for English. They read about 256 or 512 tokens of a chunk; keyword search and the reranker see the rest.
- PDF import reads embedded text only. It has no OCR.
- An LLM judge can be wrong. Its scores depend on the judge model, and the platform does not record which one you used.
- The automated tests check the LLM features against a stub server. With a live provider, only Gemini has been tried.

## Documentation

- [Evaluation](docs/evaluation.md): metrics, question files, comparison, diagnostics, benchmarks
- [Deployment](docs/deployment.md): configuration, backup, upgrades, security, troubleshooting
- [Development](docs/development.md): local set-up, tests, migrations
- [Architecture](docs/architecture.md) and [API contract](docs/api-contract.md)

## License

[MIT](LICENSE). The libraries and models it installs or downloads have their own licenses.
