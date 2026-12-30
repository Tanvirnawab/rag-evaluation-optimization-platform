"""Run six pipelines on the bundled sample dataset through the API and save the comparison report.

Needs the running stack (`docker compose up -d`). The experiments stay in the app, so you can open them.

    python scripts/benchmark_sample.py
"""

import argparse
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SMALL_CHUNKS = {"chunk_size": 400, "chunk_overlap": 50}
HYBRID = {"mode": "hybrid"}
PIPELINES = {
    "One tiny chunk": {
        "chunking": {"strategy": "fixed", "chunk_size": 100, "chunk_overlap": 0},
        "retrieval": {"top_k": 1},
    },
    "Dense, 800": {},
    "Dense, 400": {"chunking": SMALL_CHUNKS},
    "Hybrid, 400": {"chunking": SMALL_CHUNKS, "retrieval": HYBRID},
    "Hybrid + rerank, 400": {"chunking": SMALL_CHUNKS, "retrieval": HYBRID | {"rerank": True}},
    "Hybrid, sentences 800": {
        "chunking": {"strategy": "sentence", "chunk_size": 800, "chunk_overlap": 100},
        "retrieval": HYBRID,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--api", default=os.environ.get("API_URL", "http://127.0.0.1:8010"))
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "benchmarks" / "sample.md")
    args = parser.parse_args()
    key = os.environ.get("API_KEY")
    client = httpx.Client(
        base_url=f"{args.api}/api/v1", headers={"X-API-Key": key} if key else {}, timeout=60
    )

    def call(method: str, path: str, **options) -> httpx.Response:
        response = client.request(method, path, **options)
        if response.is_error:
            raise SystemExit(f"{method} {path}: {response.status_code} {response.text}")
        return response

    dataset = call("POST", "/datasets/sample").json()
    existing = {p["name"]: p for p in call("GET", "/pipelines").json()}
    ids = []
    for name, config in PIPELINES.items():
        body = {"name": name, "config": config}
        if name in existing:
            pipeline = call("PUT", f"/pipelines/{existing[name]['id']}", json=body).json()
        else:
            pipeline = call("POST", "/pipelines", json=body).json()
        experiment = {"name": name, "dataset_id": dataset["id"], "pipeline_id": pipeline["id"]}
        ids.append(call("POST", "/experiments", json=experiment).json()["id"])

    for experiment_id in ids:
        while (experiment := call("GET", f"/experiments/{experiment_id}").json())["status"] in (
            "queued",
            "running",
        ):
            time.sleep(1)
        if experiment["status"] == "failed":
            raise SystemExit(f"{experiment['name']} failed: {experiment['error']}")
        means = {name: m["mean"] for name, m in experiment["summary"]["metrics"].items()}
        findings = call("GET", f"/experiments/{experiment_id}/diagnostics").json()["findings"]
        print(experiment["name"])
        print("  ", "  ".join(f"{name} {mean:.3f}" for name, mean in means.items() if mean is not None))
        print("   findings:", ", ".join(f["code"] for f in findings) or "none", flush=True)

    report = call("POST", "/compare/report", params={"format": "md"}, json={"experiment_ids": ids})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(report.content)
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
