import csv
from datetime import UTC, datetime
from io import StringIO
from uuid import uuid4

import pytest

from rageval.contracts import ExperimentOut, ExperimentSummary, PipelineConfig
from rageval.evaluation.compare import compare
from rageval.services.reports import to_csv, to_markdown


def experiment(name, recall=0.5, dataset_id=None, **config):
    pipeline = PipelineConfig(**config)
    return ExperimentOut(
        id=uuid4(),
        name=name,
        dataset_id=dataset_id or uuid4(),
        dataset_name="data | set",
        dataset_version=3,
        question_set_hash="q",
        pipeline_id=None,
        pipeline_name="p",
        config=pipeline,
        config_hash=pipeline.config_hash(),
        status="completed",
        progress_done=2,
        progress_total=2,
        error=None,
        summary=ExperimentSummary(
            question_count=2,
            failed_count=0,
            metrics={"recall_at_k": {"mean": recall, "n": 2, "provider": "exact"}},
            latency=None,
            cost_usd=0,
            prompt_tokens=0,
            completion_tokens=0,
        ),
        created_at=datetime.now(UTC),
        started_at=None,
        finished_at=None,
    )


def rows(comparison):
    return list(csv.DictReader(StringIO(to_csv(comparison))))


def test_csv_rows():
    dataset_id = uuid4()
    one = experiment("one", 0.25, dataset_id)
    two = experiment("two", 0.75, dataset_id, retrieval={"top_k": 3})
    table = rows(compare([one, two]))
    assert len(table) == 24
    assert table[1] == {
        "metric": "recall_at_k",
        "experiment_id": str(two.id),
        "experiment_name": "two",
        "value": "0.75",
        "provider": "exact",
        "lower_is_better": "false",
        "comparable": "true",
        "is_best": "true",
        "reason": "k differs",
    }
    assert table[0]["is_best"] == "false"
    missing = next(row for row in table if row["metric"] == "faithfulness")
    assert (missing["value"], missing["provider"], missing["comparable"]) == ("", "", "false")
    assert missing["reason"]


@pytest.mark.parametrize("name", ["=1+1", "+1", "-1", "@SUM(A1)", "\t=1", "\r=1"])
def test_csv_formulas_are_escaped(name):
    # model_copy, because the API strips leading white space from names.
    table = rows(compare([experiment(name), experiment("plain = 1")]))
    assert {row["experiment_name"] for row in table} == {f"'{name}", "plain = 1"}


def test_csv_quotes_separators():
    name = 'a,"b"\nc'
    assert rows(compare([experiment(name), experiment("x")]))[0]["experiment_name"] == name


def test_markdown():
    dataset_id = uuid4()
    one = experiment("a|b\r\nc\\", 0.25, dataset_id)
    two = experiment("two", 1 / 3, dataset_id, retrieval={"top_k": 3})
    text = to_markdown(compare([one, two]))
    label = r"1. a\|b c\\"
    assert f"|  | {label} | 2. two |" in text
    assert f"| Experiment ID | {one.id} | {two.id} |" in text
    assert r"| Dataset | data \| set (version 3) | data \| set (version 3) |" in text
    assert "| retrieval.top_k | 5 | 3 |" in text
    assert "| recall_at_k (higher is better) | 0.25 (exact) | 0.333333 (exact) | 2. two | k differs |" in text
    assert "| faithfulness (higher is better) | n/a | n/a | not comparable | a value is missing |" in text
    for line in text.splitlines():
        if line.startswith("|"):
            assert line.replace(r"\|", "").count("|") in (4, 6)
