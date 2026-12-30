"""A delete click must never hit another object than the one on the screen.

Open an object in one browser tab and delete it elsewhere. A click on "Delete permanently" in the first tab
reruns the page, and the selection falls back to the first option. That one must survive.
Everything runs against the fake API, so nothing real can be lost.
"""

from uuid import UUID

import pytest

from tests.unit import test_ui_pages as ui


@pytest.fixture
def api(monkeypatch):
    return ui._install(monkeypatch, ui.FakeApi(filled=True))


def deleted(api) -> list[str]:
    return [path for method, path, _ in api.calls if method == "DELETE"]


def test_dataset(api):
    mine = api.dataset.model_copy(update={"id": UUID(int=7), "name": "Mine"})
    api.datasets = [api.dataset, mine]
    at = ui.open_page("datasets")
    at.selectbox(key="dataset").select_index(1).run()
    api.datasets.remove(mine)
    at.button(key=f"delete-dataset-{mine.id}").click().run()
    assert deleted(api) == []


def test_pipeline(api):
    at = ui.open_page("pipelines")
    at.selectbox(key="pipeline").select_index(1).run()
    gone = api.pipelines.pop(1)
    at.button(key=f"delete-pipeline-{gone.id}").click().run()
    assert deleted(api) == []


def test_experiment(api):
    first, chosen = (e for e in api.experiments if e.name in ("Hybrid run", "Dense run"))
    api.experiments = [first, chosen]
    at = ui.open_page("experiments", experiment=chosen.id)
    api.experiments = [first]
    at.button(key=f"delete-experiment-{chosen.id}").click().run()
    assert deleted(api) == []


def test_question(api, monkeypatch):
    at = ui.open_page("datasets")
    ui.by_label(at.selectbox, "Question to delete").select_index(2).run()
    chosen = ui.QUESTIONS[2]
    # Deleting the first question elsewhere renumbers the rest, and the numbers are part of the options.
    monkeypatch.setattr(ui, "QUESTIONS", ui.QUESTIONS[1:])
    at.button(key=f"delete-question-{chosen.id}").click().run()
    assert deleted(api) in ([], [f"/datasets/{api.dataset.id}/questions/{chosen.id}"])


def test_a_normal_delete_still_works(api):
    question = ui.QUESTIONS[0]
    at = ui.open_page("datasets")
    at.button(key=f"delete-question-{question.id}").click().run()
    assert deleted(api) == [f"/datasets/{api.dataset.id}/questions/{question.id}"]

    chosen = next(e for e in api.experiments if e.name == "Dense run")
    at = ui.open_page("experiments", experiment=chosen.id)
    at.button(key=f"delete-experiment-{chosen.id}").click().run()
    assert deleted(api)[1:] == [f"/experiments/{chosen.id}"]
