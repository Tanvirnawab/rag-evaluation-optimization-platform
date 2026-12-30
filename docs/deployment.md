# Deployment

The platform runs with Docker Compose on one machine. [README](../README.md#quick-start) has the first start. Run all commands here from the repository root.

## Services

| Service | Job | Address on the host | Volume | Memory limit |
|---|---|---|---|---|
| `postgres` | Documents, questions, pipelines, experiments, results | `127.0.0.1:55433` | `postgres_data` | 256 MB |
| `qdrant` | Vectors | `127.0.0.1:6335` | `qdrant_data` | 512 MB |
| `migrate` | Builds the image and updates the database schema, then exits | none | none | 256 MB |
| `api` | REST API, experiment worker, local models | `127.0.0.1:8010` | `model_cache` | 2 GB |
| `ui` | Dashboard | `127.0.0.1:8501` | none | 512 MB |

Docker prefixes the volume names with the project name, for example `rageval_postgres_data`. To use another host port, change the left port number in `docker-compose.yml`.

The start order is fixed: `migrate` waits for PostgreSQL, `api` waits for `migrate` and Qdrant, and `ui` waits for `api`. In `docker compose ps -a`, `migrate` with the state `Exited (0)` is normal.

### One API worker only

Run exactly one API process per database. The worker thread lives in the API process, and an API that starts marks every queued or running experiment as failed. A second process, a second replica or `--workers 2` would therefore stop the experiments of the first one.

## Environment variables

Put settings in a file named `.env` in the repository root. [`.env.example`](../.env.example) is a template. After a change, run `docker compose up -d`.

Set them in the file, not in your shell. The `api` container reads `.env` directly. Of the variables in your shell, only `API_KEY`, `POSTGRES_PASSWORD` and `INSTALL_JUDGES` have an effect, and they win over the file.

### Storage and models

| Variable | Default | Effect |
|---|---|---|
| `POSTGRES_PASSWORD` | `rageval` | Database password. It must be URL-safe. PostgreSQL reads it only when the volume is new, see [troubleshooting](#troubleshooting). |
| `DATABASE_URL` | `postgresql+psycopg://rageval:rageval@127.0.0.1:55433/rageval` | Database address. Compose sets its own value. |
| `QDRANT_URL` | `http://127.0.0.1:6335` | Qdrant address. Compose sets its own value. |
| `QDRANT_PREFIX` | `rageval` | Start of every collection name. Use different values if two installations share one Qdrant. |
| `MODEL_CACHE_DIR` | `.cache/models` | Folder for downloaded models. Compose sets `/models`. |
| `MODEL_THREADS` | `4` | CPU threads for each local model |

### API

| Variable | Default | Effect |
|---|---|---|
| `API_KEY` | empty | When set, every `/api/v1` request needs the header `X-API-Key`. Compose gives the same key to the dashboard. |
| `MAX_UPLOAD_MB` | `10` | Largest request body, all files of an upload together. To raise it, also raise `maxUploadSize` in `.streamlit/config.toml` and rebuild. |
| `API_URL` | `http://127.0.0.1:8010` | Dashboard only: where the API is. Compose sets its own value. |

### LLM

| Variable | Default | Effect |
|---|---|---|
| `LLM_API_KEY` | empty | Turns on the LLM generator, the diagnostic agent and, with the judge libraries, the live judge |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | Model for pipelines that name none, and for the diagnostic agent |
| `LLM_TIMEOUT_S` | `60` | Seconds per attempt. Generation and the agent try up to 3 times. The dashboard waits 200 seconds for the agent, so a higher value can end in a timeout there. |
| `LLM_REQUESTS_PER_MINUTE` | `0` | Spreads requests evenly, for providers with a rate limit. It counts each model separately and covers answers, RAGAS and DeepEval, but not the diagnostic agent. The wait is not part of the measured latency. `0` means no limit. |
| `JUDGE_MODEL` | empty | Model that judges answers. Empty means `LLM_MODEL`. |
| `JUDGE_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for two RAGAS metrics, at the same endpoint |
| `LLM_INPUT_USD_PER_1M` | `0` | USD per million prompt tokens |
| `LLM_OUTPUT_USD_PER_1M` | `0` | USD per million answer tokens |
| `INSTALL_JUDGES` | `0` | Build setting: `1` adds RAGAS and DeepEval to the image. Run `docker compose up -d --build` after a change. |

**Local LLM server.** Inside the container, `127.0.0.1` is the container itself. With Docker Desktop, use an address such as `http://host.docker.internal:11434/v1`. Docker on Linux does not know that name by default, and this Compose file does not add it. `LLM_API_KEY` must not be empty, even if your server ignores it.

## Health checks

| Service | Check |
|---|---|
| `postgres` | `pg_isready` over TCP |
| `qdrant` | `GET /readyz` |
| `api` | `GET /health`, which tests PostgreSQL and Qdrant |
| `ui` | `GET /_stcore/health` |

```sh
docker compose ps
curl http://127.0.0.1:8010/health
```

`/health` needs no key. It answers 200 with `"status": "ok"`, or 503 with `"degraded"` and the component that failed. It also shows whether an LLM is configured and which judge is active.

Docker restarts a container that exits, but not one that is only unhealthy.

## Backup and restore

PostgreSQL holds everything that cannot be rebuilt. Keep a copy of `.env` too.

### Back up PostgreSQL

This works while the platform runs:

```sh
docker compose exec postgres pg_dump -U rageval -d rageval -Fc -f tmp/rageval.dump
docker compose cp postgres:tmp/rageval.dump rageval.dump
```

The dump contains your documents and results in plain form. Store it accordingly.

### Restore PostgreSQL

This replaces the current database. Back it up first if you may need it.

```sh
docker compose stop ui api
docker compose cp rageval.dump postgres:tmp/rageval.dump
docker compose exec postgres dropdb -U rageval --force rageval
docker compose exec postgres createdb -U rageval rageval
docker compose exec postgres pg_restore -U rageval -d rageval --exit-on-error tmp/rageval.dump
```

Now [reset the vectors](#reset-the-vectors), which also starts the platform again. Do not skip this. Collections are named after the dataset and its version number. After a restore, a dataset can reach the same version number again with other documents, and would then use old vectors.

### Reset the vectors

You do not need to back up Qdrant. The next experiment or playground question on a dataset rebuilds its vectors. This can take minutes for a large dataset.

These commands delete all vectors:

```sh
docker compose stop ui api
docker compose rm --stop --force qdrant
docker volume rm rageval_qdrant_data
docker compose up -d
```

## Upgrade

1. Wait until no experiment is queued or running. A restart marks them as failed.
2. Back up PostgreSQL.
3. Get the new version and rebuild:

   ```sh
   git pull
   docker compose up -d --build
   ```

`migrate` updates the schema before the new API starts. If the update changes how documents are split or embedded, reset the vectors too: existing collections are not rebuilt by themselves.

To go back, check out the old version, restore the backup you made before the upgrade, and add `--build` to the last command.

## Expose it beyond localhost

All ports listen on `127.0.0.1`, so other machines cannot reach them. **The dashboard has no login.** It sends the API key itself, so everyone who can open it can read and delete all data and spend your LLM budget.

For a few people, an SSH tunnel is the simplest safe way. Nothing in the set-up changes:

```sh
ssh -L 8501:127.0.0.1:8501 user@your-server
```

To publish it, put a reverse proxy with TLS and a login on the same machine:

1. Before the first start, set `POSTGRES_PASSWORD` and `API_KEY` in `.env` to long random values. `openssl rand -hex 32` prints one.
2. Keep the port mappings on `127.0.0.1`. Do not publish PostgreSQL or Qdrant: this set-up gives Qdrant no authentication.
3. Let the proxy ask for a login. It must support WebSockets, which Streamlit needs.

Example for Caddy 2.8 or newer, which gets the certificate itself:

```caddyfile
rag.example.com {
    basic_auth {
        alice PASTE_THE_HASH_HERE
    }
    reverse_proxy 127.0.0.1:8501
}
```

`caddy hash-password` creates the hash. For more than a few users, use a proxy with single sign-on.

Publish the API only if other machines need it. Give it its own host name and always set `API_KEY`. `/health`, `/docs` and `/openapi.json` stay readable without a key. There is one key with full access, and no rate limit.

Data that leaves the machine:

- With an LLM key, the provider receives questions, retrieved text, answers and reference answers.
- Compose turns off the usage statistics that Qdrant sends by default. RAGAS, DeepEval and Streamlit statistics are off too.
- The first use of a local model downloads it from Hugging Face.

## Troubleshooting

Start with the state and the logs:

```sh
docker compose ps -a
docker compose logs --tail 100 api
```

| Symptom | Cause and fix |
|---|---|
| `port is already allocated` | Another program uses the port. Change the left port number in `docker-compose.yml`. |
| `password authentication failed` after you changed `POSTGRES_PASSWORD` | The volume keeps the old password. See the command below the table. |
| `migrate` did not exit with 0 | The schema update failed, so the API does not start. Read `docker compose logs migrate`. |
| Overview shows PostgreSQL or Qdrant as not reachable | Check that the container runs, then read its logs. |
| The dashboard says the `X-API-Key` header is missing or wrong | The containers started before the key changed. Run `docker compose up -d`. |
| An experiment failed with `Interrupted by a restart` | The API stopped during the run. Start the experiment again. |
| The API restarts during an experiment | It may have reached its memory limit. Lower `MODEL_THREADS`, or raise `mem_limit` of `api`. |
| The first experiment fails with `Internal error` | The model download may have failed. The container needs access to `huggingface.co`. Read the API log. |
| The judge stays `Heuristic` although a key is set | The image has no judge libraries. Set `INSTALL_JUDGES=1` and run `docker compose up -d --build`. |
| Scores are `n/a` with `ragas call failed` or `deepeval call failed` | The endpoint refused the call. Check the model names, and that it offers `JUDGE_EMBEDDING_MODEL`. |
| An upload is refused as too large | Raise `MAX_UPLOAD_MB` as described [above](#api). |
| You cannot change or delete a dataset | One of its experiments is queued or running. Wait for it. |

To change the database password of an existing volume, run this with the new password, then put the same value in `.env` and run `docker compose up -d`:

```sh
docker compose exec postgres psql -U rageval -d rageval -c "ALTER USER rageval PASSWORD 'new-password'"
```
