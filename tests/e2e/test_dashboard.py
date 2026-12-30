"""The six pages in Streamlit's own harness, but with the running API instead of a fake."""

from pathlib import Path
from uuid import UUID

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.e2e.stack import API_URL, QUESTIONS
from ui import client

pytestmark = pytest.mark.e2e

APP = str(Path(__file__).parents[2] / "ui" / "app.py")
PAGES = ["overview", "datasets", "pipelines", "experiments", "compare", "diagnostics"]
SCORES = {
    "Recall@k": "recall_at_k",
    "Precision@k": "precision_at_k",
    "MRR": "mrr",
    "NDCG@k": "ndcg_at_k",
    "Faithfulness": "faithfulness",
    "Answer relevancy": "answer_relevancy",
    "Answer correctness": "answer_correctness",
    "Citation accuracy": "citation_accuracy",
    "Hallucination": "hallucination",
}


@pytest.fixture(autouse=True)
def running_api(monkeypatch):
    monkeypatch.setenv("API_URL", API_URL)
    client._http.cache_clear()
    st.cache_data.clear()
    yield
    client._http.cache_clear()


def open_page(name: str, **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    if name != "overview":
        at.switch_page(f"views/{name}.py").run()
    return healthy(at)


def healthy(at: AppTest) -> AppTest:
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


def by_label(widgets, label: str):
    return next(w for w in widgets if w.label == label)


def table_with(at: AppTest, column: str):
    return next(frame.value for frame in at.dataframe if column in frame.value.columns)


@pytest.mark.parametrize("name", PAGES)
def test_page_renders_real_data(journey, name):
    at = open_page(name)
    assert at.title[0].value.lower() == name


def test_overview_counts_and_scores_are_those_of_the_api(journey):
    at = open_page("overview")
    datasets = journey.api.ok("GET", "/datasets").json()
    counts = {
        "Datasets": len(datasets),
        "Documents": sum(d["document_count"] for d in datasets),
        "Questions": sum(d["question_count"] for d in datasets),
    }
    shown = {m.label: m.value for m in at.metric}
    assert {name: shown[name] for name in counts} == {name: f"{n:,}" for name, n in counts.items()}
    table = table_with(at, "Experiment").set_index("Experiment")
    row = table.loc[journey.hybrid["name"]]
    recall = journey.hybrid["summary"]["metrics"]["recall_at_k"]["mean"]
    assert row["Recall@k"] == f"{recall:.3f} (exact)"


@pytest.mark.parametrize("which", ["dense", "hybrid"])
def test_experiment_page_shows_the_numbers_of_the_api(journey, which):
    experiment = getattr(journey, which)
    at = open_page("experiments", experiment=UUID(experiment["id"]))
    summary = experiment["summary"]
    shown = {m.label: m.value for m in at.metric}
    assert {label: shown[label] for label in SCORES} == {
        label: f"{summary['metrics'][name]['mean']:.3f}" for label, name in SCORES.items()
    }
    for label, name in {"Latency p50": "p50_ms", "Latency p95": "p95_ms"}.items():
        assert float(shown[label].removesuffix(" ms").replace(",", "")) == pytest.approx(
            summary["latency"][name], abs=0.51
        )
    assert shown["Tokens"] == f"{summary['prompt_tokens'] + summary['completion_tokens']:,}"
    assert shown["Failed questions"] == f"0 of {len(QUESTIONS)}"

    table = table_with(at, "Status")
    for (_, cells), row in zip(table.iterrows(), journey.api.results(experiment["id"]), strict=True):
        assert cells["Question"] == row["question"]["text"]
        for label, name in SCORES.items():
            score = next(s for s in row["result"]["scores"] if s["name"] == name)
            expected = "n/a" if score["value"] is None else f"{score['value']:.3f}"
            assert cells[f"{label} ({score['provider']})"] == expected


def test_compare_page_shows_the_comparison_of_the_api(journey):
    at = open_page("compare")
    ids = [journey.dense["id"], journey.hybrid["id"]]
    healthy(at.multiselect[0].set_value([UUID(i) for i in ids]).run())
    compared = journey.api.ok("POST", "/compare", json={"experiment_ids": ids}).json()
    table = table_with(at, "Better").set_index("Metric")
    rows = {row["metric"]: row for row in compared["metrics"]}
    for label, name in SCORES.items():
        row = rows[name]
        for letter, experiment_id in zip("AB", ids, strict=True):
            star = "★ " if experiment_id in row["best"] else ""
            assert table.loc[label, letter] == f"{star}{row['values'][experiment_id]:.3f}"
        assert table.loc[label, "Better"] == ("lower" if row["lower_is_better"] else "higher")
    for kind in ("JSON", "CSV"):
        healthy(by_label(at.radio, "Format").set_value(kind.lower()).run())


def test_diagnostics_page_shows_the_findings_of_the_api(journey):
    at = open_page("diagnostics", diagnosed=UUID(journey.poor["id"]))
    findings = journey.api.ok("GET", f"/experiments/{journey.poor['id']}/diagnostics").json()["findings"]
    text = "\n".join(e.value for e in at.text)
    assert findings
    for finding in findings:
        assert finding["explanation"] in text


def test_create_edit_and_delete_a_pipeline(api):
    """Every write goes through the page. The API then says whether it happened."""

    def stored() -> dict[str, dict]:
        return {p["name"]: p for p in api.ok("GET", "/pipelines").json()}

    name, renamed = f"{api.tag} from the page", f"{api.tag} renamed"
    at = open_page("pipelines")
    next(i for i in at.text_input if i.label == "Name" and not i.key).set_value(name)
    at.number_input(key="new-chunk_size").set_value(450)
    at.selectbox(key="new-mode").set_value("hybrid")
    at.number_input(key="new-top_k").set_value(7)
    healthy(by_label(at.button, "Create pipeline").click().run())
    created = stored()[name]
    api.pipelines.append(created["id"])
    assert created["config"]["chunking"]["chunk_size"] == 450
    assert created["config"]["retrieval"]["mode"] == "hybrid"
    assert created["config"]["retrieval"]["top_k"] == 7

    choose_pipeline(at, name)
    key = f"edit-{created['id']}-{created['config_hash']}"
    at.text_input(key=f"{key}-name").set_value(renamed)
    at.checkbox(key=f"{key}-rerank").check()
    healthy(by_label(at.button, "Save changes").click().run())
    assert stored()[renamed]["config"]["retrieval"]["rerank"] is True

    choose_pipeline(at, renamed)
    # A lost selection falls back to the first pipeline, which can belong to someone else.
    assert at.selectbox(key="pipeline").value.name == renamed
    healthy(at.button(key=f"delete-pipeline-{created['id']}").click().run())
    assert not {name, renamed} & set(stored())
    assert "Deleted" in at.success[0].value


def choose_pipeline(at: AppTest, name: str) -> None:
    box = at.selectbox(key="pipeline")
    healthy(box.select_index(box.options.index(name)).run())


def test_playground_on_the_page(journey):
    at = open_page("pipelines")
    box = by_label(at.selectbox, "Dataset")
    box.select_index(next(i for i, name in enumerate(box.options) if journey.api.tag in name))
    box = by_label(at.selectbox, "Pipeline")
    box.select_index(next(i for i, name in enumerate(box.options) if f"{journey.api.tag} dense" in name))
    at.text_area[0].set_value(QUESTIONS[0]["text"])
    healthy(by_label(at.button, "Ask").click().run())
    assert any("31 days" in element.value for element in at.text)
