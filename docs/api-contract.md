# API contract

Every path below starts with `/api/v1`, except `/health`. Types are from `src/rageval/contracts.py`. Metric definitions and comparison rules are in [architecture.md](architecture.md).

## Conventions

- JSON in and out, UTF-8, unless a section says otherwise. Unknown request fields are rejected with 422.
- IDs are UUIDs. Times are ISO 8601 with a time zone.
- Lists are plain JSON arrays without paging, except experiment results.
- **Auth:** when `API_KEY` is set, every `/api/v1` request needs the header `X-API-Key`. A missing or wrong key gives 401. `/health`, `/docs` and `/openapi.json` never need a key. When `API_KEY` is not set, the header is ignored.
- **Body size:** a request body larger than `MAX_UPLOAD_MB` × 1024 × 1024 bytes gives 413. This counts the whole body, so it covers all files of an upload together. A request with a chunked body and no `Content-Length` gives 411.
- A 204 response has no body.

### Errors

Every error, including unknown routes and validation errors, has the type `ErrorOut`:

```json
{
  "code": "validation_error",
  "message": "The request is not valid.",
  "details": [{"field": "body.questions.3.evidence.0.quote", "message": "The quote does not occur in 'leave-policy'."}]
}
```

`message` can be shown to users. `details` is always present and is empty unless there are field-level problems. It holds at most 100; with more, `message` gives the total. `field` is the location joined with dots. Errors never echo the submitted value or a stack trace.

| Status | `code` | Meaning |
|---|---|---|
| 401 | `unauthorized` | Missing or wrong API key |
| 404 | `not_found` | Unknown route, or an ID in the path or body that does not exist |
| 405 | `method_not_allowed` | |
| 409 | `conflict` | Name already used, or the current state forbids the action |
| 409 | `llm_not_configured` | The config uses provider `openai` and no LLM key is set |
| 411 | `length_required` | |
| 413 | `payload_too_large` | |
| 415 | `unsupported_media_type` | File suffix is not `.txt`, `.md` or `.pdf` |
| 422 | `validation_error` | Malformed input, including text with NUL characters |
| 422 | `unreadable_document` | The file has no readable text |
| 502 | `llm_error` | The LLM endpoint failed (playground only) |
| 503 | `dependency_unavailable` | PostgreSQL or Qdrant cannot be reached |
| 500 | `internal_error` | |

401, 405, 411, 413, 422 `validation_error`, 500 and 503 can occur anywhere they make sense. The tables below list only the other errors.

## Health

| Method and path | Response | Status |
|---|---|---|
| `GET /health` | `HealthOut` | 200 when `status` is `ok`, 503 when it is `degraded` |

The body is `HealthOut` in both cases, not `ErrorOut`. `components` has the keys `postgres` and `qdrant`. Each check times out after 2 seconds. `detail` holds only the exception class name, because this route is public.

`llm_configured` is true when an LLM key is set. `judge` is `live` when a key is set and RAGAS is installed, otherwise `heuristic`.

## Datasets

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `GET /datasets` | | 200 `list[DatasetOut]`, newest first | |
| `POST /datasets` | `DatasetCreate` | 201 `DatasetOut` | 409 name used |
| `POST /datasets/sample` | no body | 201 `DatasetOut` | |
| `GET /datasets/{dataset_id}` | | 200 `DatasetOut` | 404 |
| `DELETE /datasets/{dataset_id}` | | 204 | 404; 409 active experiment |

- `POST /datasets/sample` loads `data/sample/` (12 documents, 40 questions) as a dataset named `Halden Robotics (sample)`. If a dataset with that name exists, it is returned unchanged with **200**.
- Deleting a dataset also deletes its documents, questions, vectors, experiments and results. The UI must say so and ask for confirmation.
- "Active experiment" here and below means one of the dataset's experiments is `queued` or `running`.
- Names are unique and case-sensitive.

## Documents

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `GET /datasets/{dataset_id}/documents` | | 200 `list[DocumentOut]`, by title | 404 |
| `POST /datasets/{dataset_id}/documents` | `multipart/form-data` | 201 `list[DocumentOut]`, in upload order | 404; 409 title used, or active experiment; 415; 422 `unreadable_document` |
| `GET /datasets/{dataset_id}/documents/{document_id}` | | 200 `DocumentText` | 404 |
| `DELETE /datasets/{dataset_id}/documents/{document_id}` | | 204 | 404; 409 a question cites it, or active experiment |

- `DocumentText.text` is the parsed text. The offsets in `Question.gold` and in chunks point into it.
- The form field is `files`, repeated once per file, 1 to 20 files.
- The title is the file name without folder and suffix, trimmed: `leave-policy.md` becomes `leave-policy`. It must have 1 to 200 characters. Titles are unique in a dataset, so `a.md` and `a.pdf` conflict, also within one request.
- The upload is all or nothing: if one file fails, none is stored. The message names the file.
- Text files must be UTF-8. The file suffix decides the parser; the `Content-Type` of the part is ignored.
- Each successful upload request or delete raises `DatasetOut.version` by 1.
- To delete a cited document, delete the questions that cite it first.

## Questions

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `GET /datasets/{dataset_id}/questions` | | 200 `list[Question]`, in import order | 404 |
| `POST /datasets/{dataset_id}/questions` | `QuestionsImport` | 201 `list[Question]`, in request order | 404; 409 duplicate text, or active experiment |
| `DELETE /datasets/{dataset_id}/questions/{question_id}` | | 204 | 404; 409 active experiment |

- The import adds to existing questions and is all or nothing. A question text that already exists in the dataset, or occurs twice in the request, gives 409, so repeating an import by accident is harmless.
- `evidence[].document` is a document title in this dataset. An unknown title gives 422.
- `evidence[].quote` must occur **exactly once** in that document, after `\r\n` becomes `\n`. Zero or several matches give 422. The server turns the quote into character offsets in `Question.gold`.
- Evidence without a quote makes the whole document count as evidence.
- `Question.gold[].document_id` equals `DocumentOut.id`.

## Pipelines

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `GET /pipelines` | | 200 `list[PipelineOut]`, newest first | |
| `POST /pipelines` | `PipelineCreate` | 201 `PipelineOut` | 409 name used |
| `GET /pipelines/{pipeline_id}` | | 200 `PipelineOut` | 404 |
| `PUT /pipelines/{pipeline_id}` | `PipelineCreate` | 200 `PipelineOut` | 404; 409 name used |
| `DELETE /pipelines/{pipeline_id}` | | 204 | 404 |

- `PUT` replaces the name and the whole config. Omitted config fields take their defaults.
- Experiments keep their own copy of the config, so editing or deleting a pipeline never changes them. After a delete, their `pipeline_id` is null.
- A pipeline with provider `openai` can be saved without an LLM key, but not run.

## Experiments

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `GET /experiments` | | 200 `list[ExperimentOut]`, newest first | |
| `POST /experiments` | `ExperimentCreate` | 202 `ExperimentOut` with status `queued` | 404 dataset or pipeline; 409 dataset has no documents or no questions; 409 `llm_not_configured` |
| `GET /experiments/{experiment_id}` | | 200 `ExperimentOut` | 404 |
| `GET /experiments/{experiment_id}/results?limit=50&offset=0` | | 200 `list[ResultOut]`, in question order | 404 |
| `DELETE /experiments/{experiment_id}` | | 204 | 404; 409 while `queued` or `running` |

- Experiments run one at a time, in the order they were created. Poll `GET /experiments/{experiment_id}` about every 2 seconds until the status is `completed` or `failed`.
- `summary` is null until the status is `completed`. `error` is null unless it is `failed`.
- `config` is the snapshot that ran. For provider `openai` its `model` is always filled in, so `config_hash` can differ from the pipeline's.
- Experiment names need not be unique.
- Results: `limit` is 1 to 200 (default 50), `offset` is 0 or more (default 0). The total number of rows is always `ExperimentOut.progress_done`. Results can be read while the experiment runs.
- A failed question has `result.error` set, `result.output` null and `result.scores` empty. A completed experiment can contain some.
- `StageTimings` has no total in JSON. Add up the four fields.

## Compare and report export

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `POST /compare` | `CompareRequest` | 200 `ComparisonOut` | 404; 409 an experiment is not `completed` |
| `POST /compare/report?format=md` | `CompareRequest` | 200 file | same as `/compare` |

- `experiments` in the response follows the request order. `metrics` always has these 12 rows in this order: `recall_at_k`, `precision_at_k`, `mrr`, `ndcg_at_k`, `faithfulness`, `answer_relevancy`, `answer_correctness`, `citation_accuracy`, `hallucination`, `latency_p50_ms`, `latency_p95_ms`, `cost_usd`.
- Experiments on different datasets are not an error. Their rows come back with `comparable: false`, an empty `best` and a `reason`.
- When `comparable` is true, a non-null `reason` is a note to show, for example that `k` differs.

`format` is `md`, `json` or `csv` and defaults to `md`. The response has `Content-Disposition: attachment; filename="rageval-comparison.<format>"`.

| Format | `Content-Type` | Content |
|---|---|---|
| `json` | `application/json` | exactly the `ComparisonOut` from `/compare` |
| `md` | `text/markdown; charset=utf-8` | experiment names, IDs, datasets and configs, then the metric table with providers, winners and reasons |
| `csv` | `text/csv; charset=utf-8` | one row per metric and experiment: `metric,experiment_id,experiment_name,value,provider,lower_is_better,comparable,is_best,reason` |

In CSV, a missing value is an empty cell, and a text cell that starts with `=`, `+`, `-`, `@`, tab or carriage return gets a leading `'`, so a spreadsheet does not run it as a formula. In Markdown, `|` and line breaks in names are escaped.

## Diagnostics

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `GET /experiments/{experiment_id}/diagnostics` | | 200 `DiagnosticReport`, `agent` is null | 404; 409 not `completed` |
| `POST /experiments/{experiment_id}/diagnostics` | no body | 200 `DiagnosticReport`, `agent` is set | 404; 409 not `completed` |

- `GET` runs the rules only. It is fast and free.
- `POST` runs the same rules and then the LLM agent. It makes a paid LLM call, and the answer is not stored, so call it only on a user action. Allow 200 seconds, because the LLM client retries.
- Without a key, or when the LLM call fails, `POST` still returns 200. `agent.available` is false and `agent.reason` says why. Show the reason; do not show it as an error page.
- `findings` is ordered by severity, high first. An empty list means no rule fired.
- `Evidence.question_ids` match `ResultOut.question.id` of the same experiment.

## Playground

| Method and path | Request | Success | Errors |
|---|---|---|---|
| `POST /playground/query` | `PlaygroundRequest` | 200 `PipelineOutput` | 404; 409 dataset has no documents; 409 `llm_not_configured`; 502 |

Runs one question against a dataset with any config, saved or not. Nothing is stored and nothing is scored. The first call for a new combination of dataset, embedding model and chunking builds the index, which can take minutes. Use a client timeout of 600 seconds and show a progress message.
