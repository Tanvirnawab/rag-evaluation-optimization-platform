"""Unusual input, limits and simultaneous clients against the running stack."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

pytestmark = pytest.mark.e2e

RERANKED = {"mode": "hybrid", "rerank": True, "top_k": 50, "candidate_k": 100}


def values(row: dict) -> dict:
    return {s["name"]: s["value"] for s in row["result"]["scores"]}


def test_unicode_everywhere_and_top_k_above_the_number_of_chunks(api):
    dataset_id = api.dataset("データ 🤖")
    name, text = "文書 🍲 café.md", "Der Roboter 🤖 wiegt 48 kg. 会社の休暇は二十七日です。"
    files = [("files", (name, text.encode()))]
    (document,) = api.ok("POST", f"/datasets/{dataset_id}/documents", 201, files=files).json()
    assert document["title"] == "文書 🍲 café"
    question = {
        "text": "Wie viel wiegt der Roboter 🤖?",
        "evidence": [{"document": document["title"], "quote": "🤖 wiegt 48 kg"}],
    }
    (stored,) = api.questions(dataset_id, question)
    gold = stored["gold"][0]
    assert text[gold["start"] : gold["end"]] == "🤖 wiegt 48 kg"

    experiment = api.run(dataset_id, api.pipeline("Größe 🧪", retrieval=RERANKED), "Lauf 🏁")
    assert experiment["name"].endswith("Lauf 🏁")
    (row,) = api.results(experiment["id"])
    assert len(row["result"]["output"]["retrieved"]) == 1
    assert "🤖 wiegt 48 kg" in row["result"]["output"]["answer"]["text"]
    assert values(row)["recall_at_k"] == values(row)["precision_at_k"] == 1


def test_one_word_and_one_very_long_line(api):
    dataset_id = api.dataset("sizes")
    documents = api.upload(dataset_id, word_txt=b"Banana", line_txt=b"x" * 100_000)
    api.questions(
        dataset_id,
        {"text": "Is there a banana?", "evidence": [{"document": "word", "quote": "Banana"}]},
        {"text": "???"},
    )
    pipeline_id = api.pipeline("sizes", chunking={"chunk_size": 4000, "chunk_overlap": 0})
    experiment = api.run(dataset_id, pipeline_id)
    assert experiment["summary"]["failed_count"] == 0
    found, no_gold = api.results(experiment["id"])
    assert found["result"]["output"]["retrieved"][0]["chunk"]["document_id"] == documents["word"]
    assert values(found)["recall_at_k"] == 1
    details = {s["name"]: s["detail"] for s in no_gold["result"]["scores"] if s["value"] is None}
    assert details["recall_at_k"] == details["citation_accuracy"] == "no gold evidence"
    assert no_gold["result"]["output"]["answer"]["citations"] == []


def test_the_same_run_twice_gives_the_same_scores_and_a_tie(journey):
    api = journey.api
    again = api.run(journey.dataset_id, journey.hybrid["pipeline_id"], "again")
    first, second = api.results(journey.hybrid["id"]), api.results(again["id"])
    assert [r["result"]["scores"] for r in first] == [r["result"]["scores"] for r in second]
    ids = [journey.hybrid["id"], again["id"]]
    rows = api.ok("POST", "/compare", json={"experiment_ids": ids}).json()["metrics"]
    assert all(row["best"] == ids for row in rows if not row["metric"].startswith("latency"))


@pytest.mark.parametrize(
    "body", [b"", b"{oops", b"[]", b"[" * 50_000, b'{"name":"\xff"}', b'{"name":"\\ud800"}']
)
def test_broken_json_is_a_validation_error(http, body):
    response = http.post("/datasets", content=body, headers={"Content-Type": "application/json"})
    assert (response.status_code, response.json()["code"]) == (422, "validation_error")


def test_import_near_the_size_limit(api):
    dataset_id = api.dataset("large")
    api.upload(dataset_id, a_txt=b"The gate opens at seven.")
    evidence = [{"document": "a", "quote": "at seven"}]
    items = [{"text": f"{n} {'p' * 1800}", "evidence": evidence} for n in range(5000)]
    assert 9_000_000 < len(json.dumps({"questions": items})) < 10 * 1024 * 1024
    assert [q["text"] for q in api.questions(dataset_id, *items)] == [item["text"] for item in items]
    path = f"/datasets/{dataset_id}/questions"
    too_large = {"questions": [{"text": "more", "reference_answer": "p" * (10 * 1024 * 1024)}]}
    assert api.ok("POST", path, 413, json=too_large).json()["code"] == "payload_too_large"
    assert api.ok("GET", f"/datasets/{dataset_id}").json()["question_count"] == 5000


def test_simultaneous_clients(api, http, collections):
    dataset_id = api.dataset("race")
    api.upload(dataset_id, a_txt=b"The gate opens at seven.")
    question = {"dataset_id": dataset_id, "config": {}, "question": "When does the gate open?"}
    with ThreadPoolExecutor(8) as pool:
        asked = list(pool.map(lambda _: http.post("/playground/query", json=question), range(8)))
        assert {r.status_code for r in asked} == {200}
        assert len({r.json()["answer"]["text"] for r in asked}) == 1
        assert len(collections(dataset_id)) == 2  # built once: the vectors and their ready marker

        requests = [
            lambda: http.post("/playground/query", json=question),
            lambda: http.delete(f"/datasets/{dataset_id}"),
        ] * 4
        statuses = [r.status_code for r in pool.map(lambda send: send(), requests)]
    assert statuses.count(204) == 1
    assert set(statuses) <= {200, 204, 404}, statuses
    assert collections(dataset_id) == []
