# Development

This guide sets up Python on your machine. To only use the platform, follow the [quick start](../README.md#quick-start).

## Set-up

You need Python 3.11, the version of the Docker image, and Docker for PostgreSQL and Qdrant. On macOS the pinned packages need Apple silicon and macOS 14 or newer. On other Macs, use Docker.

Run everything from the repository root.

Linux and macOS:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows, in PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then on every system:

```sh
python -m pip install -r requirements.lock "pytest>=8.3" "ruff>=0.8"
docker compose up -d postgres qdrant
```

For the LLM judges, also add `-r requirements-judges.lock` to the `pip` command.

The defaults in `src/rageval/config.py` match the ports of the two containers, so you need no `.env`. If you create one, the API and Alembic read it from the current folder. [Deployment](deployment.md#environment-variables) explains the variables.

## Run the API and the dashboard without Docker

This set-up does not install the `rageval` package, so Python has to find it in `src`. Set `PYTHONPATH` in each terminal:

```sh
export PYTHONPATH=src          # Linux, macOS, Git Bash
```

```powershell
$env:PYTHONPATH = "src"        # PowerShell
```

First terminal, the schema and the API:

```sh
docker compose stop ui api
alembic upgrade head
python -m uvicorn rageval.api.main:app --port 8010 --workers 1
```

Always stop the `api` container first. An API that starts marks every running experiment in the same database as failed.

Second terminal, the dashboard on <http://127.0.0.1:8501>:

```sh
python -m streamlit run ui/app.py
```

The dashboard does not read `.env`. If you use an API key or another API port, set `API_KEY` and `API_URL` as environment variables in the second terminal.

## Tests

`pytest` sets the import path itself. Markers name what a test needs:

| Marker | Needs |
|---|---|
| none | Only Python |
| `integration` | PostgreSQL and Qdrant |
| `models` | Local models, about 250 MB on first use |
| `judges` | The packages from `requirements-judges.lock`. No key: the tests use a stub LLM server. |
| `e2e` | The running Docker stack. The tests delete what they create. |

```sh
python -m pytest tests/unit                          # needs nothing else
python -m pytest -m "integration and not models"     # database and API
python -m pytest -m models                           # retrieval with real models
python -m pytest -m judges                           # RAGAS and DeepEval
python -m pytest -m e2e                              # the running stack, after docker compose up -d --build
python -m pytest                                     # everything
```

- Integration tests create their own database and collections, and delete them afterwards. Your data stays as it is.
- If PostgreSQL or Qdrant is not reachable, integration tests are skipped. Set `REQUIRE_SERVICES=1` to make them fail instead, for example in CI.
- Unit, integration, model and judge tests ignore the API and LLM keys in your `.env`, so they cost nothing.
- The `e2e` tests use the running stack with its settings. If the stack has an LLM key and `INSTALL_JUDGES=1`, the LLM judges score every test question. That uses your quota, and on a free tier the tests can run into their time limit. To avoid it, empty `LLM_API_KEY` in `.env` and run `docker compose up -d` before the tests. Put the key back and run it again afterwards.

## Lint and format

```sh
ruff check .
ruff format .
```

The rules are in `pyproject.toml`. The [coding standards](architecture.md#coding-standards) cover what a tool cannot check.

## Change dependencies

`pyproject.toml` holds the allowed ranges. The Docker image installs the exact versions from `requirements.lock` and `requirements-judges.lock`. After a change in `pyproject.toml`, rebuild both files. The script needs [uv](https://docs.astral.sh/uv/) and a POSIX shell, such as Git Bash on Windows:

```sh
sh scripts/lock.sh
```

It resolves for Linux and Python 3.11. It deletes both files first, so it also picks up new versions of unchanged dependencies. If it fails, get them back with `git checkout -- requirements.lock requirements-judges.lock`.

Check both files for known vulnerabilities with [pip-audit](https://pypi.org/project/pip-audit/):

```sh
pip-audit --no-deps --disable-pip -r requirements.lock
pip-audit --no-deps --disable-pip -r requirements-judges.lock
```

On 2026-12-30 it reported one: CVE-2026-137940 in Pillow, which had no fixed version yet. `ImageMath` crashes on one kind of division. Streamlit and fastembed bring Pillow in, and this project never calls `ImageMath`.

## Add a migration

1. Change the tables in `src/rageval/db/models.py`.
2. Create the migration with the next number:

   ```sh
   alembic upgrade head
   alembic revision --autogenerate --rev-id 0002 -m "Add dataset owner"
   ```

3. Read the new file in `migrations/versions/`, and correct it. Autogenerate sees a renamed column as a deleted and a new one, which loses the data.
4. Write `downgrade()` too. The tests run it.
5. Apply and test it:

   ```sh
   alembic upgrade head
   python -m pytest tests/integration/test_db_migrations.py
   ```

Docker applies new migrations when you run `docker compose up -d --build`. Update the [schema table](architecture.md#database-schema) as well.

## Code layout

| Path | Content |
|---|---|
| `src/rageval/` | The Python package |
| `ui/` | The Streamlit dashboard, which uses the REST API only |
| `migrations/` | Alembic migrations |
| `data/sample/` | The sample dataset |
| `scripts/` | Benchmark and lock file scripts |
| `tests/` | `unit/`, `integration/` and a stub LLM server |

Each module may import only certain others. The rules are in [Module boundaries](architecture.md#module-boundaries), the internal interfaces [below them](architecture.md#internal-interfaces), and the REST API in [api-contract.md](api-contract.md). If you change behaviour that one of these files describes, change the file in the same commit.
