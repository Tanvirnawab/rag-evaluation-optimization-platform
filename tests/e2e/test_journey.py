"""The whole user journey over HTTP: from an empty dataset to a report, and back to nothing."""

import csv
import io
from math import log2
from statistics import fmean, median, quantiles

import httpx
import pytest

from tests.e2e.stack import LEAVE, QUESTIONS, QUOTES, UI_URL, make_pdf

pytestmark = pytest.mark.e2e

RETRIEVAL = ["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k"]
GENERATION = ["faithfulness", "answer_relevancy", "answer_correctness", "citation_accuracy", "hallucination"]
SPEED = ["latency_p50_ms", "latency_p95_ms", "cost_usd"]


def test_content_is_stored_as_given(journey):
    api, path = journey.api, f"/datasets/{journey.dataset_id}"
    dataset = api.ok("GET", path).json()
    assert (dataset["document_count"], dataset["question_count"], dataset["version"]) == (
        3,
        len(QUESTIONS),
        2,
    )
    texts = {
        title: api.ok("GET", f"{path}/documents/{id_}").json()["text"]
        for title, id_ in journey.documents.items()
    }
    assert texts["leave"] == LEAVE
    assert QUOTES["filter"] in texts["lifter"]
    assert [q["text"] for q in journey.questions] == [q["text"] for q in QUESTIONS]
    by_id = {id_: texts[title] for title, id_ in journey.documents.items()}
    for given, stored in zip(QUESTIONS, journey.questions, strict=True):
        quotes = [e.get("quote") for e in given.get("evidence", [])]
        assert quotes == [
            None if g["start"] is None else by_id[g["document_id"]][g["start"] : g["end"]]
            for g in stored["gold"]
        ]


def by_hand(question: dict, retrieved: list[dict], k: int) -> dict[str, float | None]:
    """The metric definitions of docs/architecture.md, for this data only and without product code.

    Valid because no gold here repeats or mixes a document with a span in it, and no chunk holds two items.
    """
    gold = question["gold"]
    if not gold:
        return dict.fromkeys(RETRIEVAL)
    chunks = [r["chunk"] for r in retrieved]
    whole = gold[0]["start"] is None
    if whole:
        documents = list(dict.fromkeys(c["document_id"] for c in chunks))[:k]
        found_at = [documents.index(g["document_id"]) + 1 for g in gold if g["document_id"] in documents]
        size = len(documents)
    else:
        found_at = []
        for g in gold:
            wanted = {(g["document_id"], i) for i in range(g["start"], g["end"])}
            shares = [
                len(wanted & {(c["document_id"], i) for i in range(c["start"], c["end"])}) / len(wanted)
                for c in chunks
            ]
            found_at += [rank for rank, share in enumerate(shares, 1) if share >= 0.5][:1]
        assert len(set(found_at)) == len(found_at)
        size = len(chunks)
    return {
        "recall_at_k": len(found_at) / len(gold),
        "precision_at_k": len(found_at) / size,
        "mrr": 1 / min(found_at) if found_at else 0,
        "ndcg_at_k": sum(1 / log2(r + 1) for r in found_at) / sum(1 / log2(r + 2) for r in range(len(gold))),
    }


@pytest.mark.parametrize("which", ["dense", "hybrid"])
def test_results_agree_with_a_hand_check(journey, which):
    experiment = getattr(journey, which)
    assert (experiment["status"], experiment["error"]) == ("completed", None)
    assert experiment["progress_done"] == experiment["progress_total"] == len(QUESTIONS)
    rows = journey.api.results(experiment["id"])
    assert [r["question"] for r in rows] == journey.questions

    expected = []
    for row in rows:
        output, scores = row["result"]["output"], row["result"]["scores"]
        assert row["result"]["error"] is None
        assert [s["name"] for s in scores] == RETRIEVAL + GENERATION
        assert [r["rank"] for r in output["retrieved"]] == [1, 2, 3]
        ordered = [r["score"] for r in output["retrieved"]]
        assert ordered == sorted(ordered, reverse=True)
        value = {s["name"]: s["value"] for s in scores}
        expected.append(by_hand(row["question"], output["retrieved"], 3))
        assert {name: value[name] for name in RETRIEVAL} == pytest.approx(expected[-1])
        assert all(s["detail"] for s in scores if s["value"] is None)

    metrics = experiment["summary"]["metrics"]
    for name in RETRIEVAL:
        scored = [e[name] for e in expected if e[name] is not None]
        assert metrics[name] == {"mean": pytest.approx(fmean(scored)), "n": len(scored), "provider": "exact"}
    assert metrics["answer_correctness"]["n"] == 4
    # Easy questions in a tiny corpus: a search that finds nothing would also "agree with the hand check".
    assert metrics["recall_at_k"]["mean"] >= 0.8


def test_chunks_are_cut_from_the_documents(journey):
    path = f"/datasets/{journey.dataset_id}/documents"
    texts = {id_: journey.api.ok("GET", f"{path}/{id_}").json()["text"] for id_ in journey.documents.values()}
    for experiment in (journey.dense, journey.hybrid):
        for row in journey.api.results(experiment["id"]):
            for item in row["result"]["output"]["retrieved"]:
                chunk = item["chunk"]
                assert chunk["text"] == texts[chunk["document_id"]][chunk["start"] : chunk["end"]]
                assert len(chunk["text"]) <= 150


def test_latency_comes_from_the_stages(journey):
    for experiment in (journey.dense, journey.hybrid):
        stages = [r["result"]["output"]["timings"] for r in journey.api.results(experiment["id"])]
        totals = sorted(sum(s.values()) for s in stages)
        latency = experiment["summary"]["latency"]
        assert latency["p50_ms"] == pytest.approx(median(totals))
        assert latency["p95_ms"] == pytest.approx(quantiles(totals, n=20, method="inclusive")[-1])
        assert latency["stage_mean_ms"]["embed_ms"] == pytest.approx(fmean(s["embed_ms"] for s in stages))
    assert journey.dense["summary"]["latency"]["stage_mean_ms"]["rerank_ms"] < 1
    assert journey.hybrid["summary"]["latency"]["stage_mean_ms"]["rerank_ms"] > 1


def comparison(journey) -> tuple[dict, dict]:
    body = {"experiment_ids": [journey.dense["id"], journey.hybrid["id"]]}
    return body, journey.api.ok("POST", "/compare", json=body).json()


def test_comparison_names_the_better_run(journey):
    _, compared = comparison(journey)
    ids = [journey.dense["id"], journey.hybrid["id"]]
    assert [e["id"] for e in compared["experiments"]] == ids
    assert [row["metric"] for row in compared["metrics"]] == RETRIEVAL + GENERATION + SPEED
    for row in compared["metrics"]:
        name = row["metric"]
        for experiment in (journey.dense, journey.hybrid):
            summary = experiment["summary"]
            stored = {
                "latency_p50_ms": summary["latency"]["p50_ms"],
                "latency_p95_ms": summary["latency"]["p95_ms"],
                "cost_usd": summary["cost_usd"],
            } | {metric: m["mean"] for metric, m in summary["metrics"].items()}
            assert row["values"][experiment["id"]] == stored[name]
        assert row["comparable"], row
        lower = name in ("hallucination", *SPEED)
        assert row["lower_is_better"] is lower
        best = (min if lower else max)(row["values"].values())
        assert row["best"] == [i for i in ids if abs(row["values"][i] - best) < 1e-9]


def test_reports_say_what_the_comparison_says(journey):
    body, compared = comparison(journey)

    def report(kind: str) -> httpx.Response:
        response = journey.api.ok("POST", "/compare/report", params={"format": kind}, json=body)
        assert f"rageval-comparison.{kind}" in response.headers["content-disposition"]
        return response

    assert report("json").json() == compared

    rows = list(csv.DictReader(io.StringIO(report("csv").text)))
    assert len(rows) == 12 * 2
    expected = {row["metric"]: row for row in compared["metrics"]}
    for row in rows:
        metric = expected[row["metric"]]
        assert float(row["value"]) == metric["values"][row["experiment_id"]]
        assert (row["is_best"] == "true") is (row["experiment_id"] in metric["best"])

    markdown = report("md").text
    lines = {line.split(" ")[1]: line for line in markdown.splitlines() if line.startswith("| ")}
    for name, metric in expected.items():
        cells = [cell.strip() for cell in lines[name].split("|")]
        for cell, experiment_id in zip(cells[2:4], body["experiment_ids"], strict=True):
            assert float(cell.split(" ")[0]) == pytest.approx(metric["values"][experiment_id], rel=1e-5)
        assert cells[4].count(journey.api.tag) == len(metric["best"])
    assert all(experiment_id in markdown for experiment_id in body["experiment_ids"])


def test_diagnostics_with_and_without_the_agent(journey, http):
    path = f"/experiments/{journey.poor['id']}/diagnostics"
    rules = journey.api.ok("GET", path).json()
    assert rules["agent"] is None
    assert "evidence_cut_by_chunks" in {f["code"] for f in rules["findings"]}
    known = {q["id"] for q in journey.questions}
    for finding in rules["findings"]:
        assert finding["evidence"]
        assert {i for e in finding["evidence"] for i in e["question_ids"]} <= known
    if http.get(str(http.base_url).replace("/api/v1/", "/health")).json()["llm_configured"]:
        pytest.skip("An LLM key is configured, so asking the agent would cost money")
    asked = journey.api.ok("POST", path).json()
    assert asked["findings"] == rules["findings"]
    assert asked["agent"]["available"] is False
    assert asked["agent"]["reason"]
    assert not asked["agent"]["summary"] and not asked["agent"]["recommendations"]


def test_playground_answers_like_the_experiment(journey):
    body = {
        "dataset_id": journey.dataset_id,
        "config": journey.dense["config"],
        "question": QUESTIONS[0]["text"],
    }
    output = journey.api.ok("POST", "/playground/query", json=body).json()
    stored = journey.api.results(journey.dense["id"])[0]["result"]["output"]
    assert output["answer"] == stored["answer"]
    assert "31 days" in output["answer"]["text"]
    assert [r["chunk"] for r in output["retrieved"]] == [r["chunk"] for r in stored["retrieved"]]


def test_used_content_is_protected_until_it_is_unused(api):
    dataset_id = api.dataset("protected")
    document_id = api.upload(dataset_id, a_txt=b"The gate opens at seven.")["a"]
    (question,) = api.questions(
        dataset_id, {"text": "When does it open?", "evidence": [{"document": "a", "quote": "at seven"}]}
    )
    path = f"/datasets/{dataset_id}"
    assert api.ok("DELETE", f"{path}/documents/{document_id}", 409).json()["code"] == "conflict"
    api.ok("DELETE", f"{path}/questions/{question['id']}", 204)
    api.ok("DELETE", f"{path}/documents/{document_id}", 204)
    assert api.ok("GET", path).json()["version"] == 3


def test_deleting_everything_leaves_nothing_behind(api, collections):
    dataset_id = api.dataset("deleted")
    api.upload(dataset_id, a_txt=b"The gate opens at seven.", b_pdf=make_pdf("The gate closes at nine."))
    api.questions(dataset_id, {"text": "When does the gate close?", "evidence": [{"document": "b"}]})
    pipeline_id = api.pipeline("deleted")
    experiment = api.run(dataset_id, pipeline_id)
    assert len(collections(dataset_id)) == 2  # the vectors and their ready marker
    kept = api.run(dataset_id, pipeline_id, "kept")

    api.ok("DELETE", f"/experiments/{experiment['id']}", 204)
    api.ok("GET", f"/experiments/{experiment['id']}/results", 404)
    api.ok("DELETE", f"/pipelines/{pipeline_id}", 204)
    assert api.ok("GET", f"/experiments/{kept['id']}").json()["pipeline_id"] is None

    # Right after its experiment, which the last request of `run` saw as completed.
    api.ok("DELETE", f"/datasets/{dataset_id}", 204)
    assert collections(dataset_id) == []
    for path in (
        f"/datasets/{dataset_id}",
        f"/datasets/{dataset_id}/documents",
        f"/datasets/{dataset_id}/questions",
        f"/experiments/{kept['id']}",
        f"/pipelines/{pipeline_id}",
    ):
        assert api.ok("GET", path, 404).json()["code"] == "not_found"


def test_the_dashboard_container_serves_the_app():
    page = httpx.get(UI_URL, timeout=30)
    assert page.status_code == 200
    assert "streamlit" in page.text.lower()
