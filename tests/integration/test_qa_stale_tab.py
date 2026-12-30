"""KNOWN BUG, so these tests are expected to fail: a delete click can hit the wrong object.

Open an object in one browser tab and delete it elsewhere. A click on "Delete permanently" in the first tab
reruns the page, the selection falls back to the first option, and that one is deleted without a warning.
Remove the xfail mark together with the fix. Everything runs against the fake API, so nothing real is lost.
"""

from uuid import UUID

import pytest

from tests.unit import test_ui_pages as ui

pytestmark = pytest.mark.xfail(strict=True, reason="BUG: delete_control deletes the fallback selection")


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
    at.button(key="delete-dataset").click().run()
    assert f"/datasets/{api.dataset.id}" not in deleted(api)


def test_pipeline(api):
    at = ui.open_page("pipelines")
    at.selectbox(key="pipeline").select_index(1).run()
    api.pipelines.pop(1)
    at.button(key="delete-pipeline").click().run()
    assert f"/pipelines/{api.pipelines[0].id}" not in deleted(api)


def test_experiment(api):
    first, chosen = (e for e in api.experiments if e.name in ("Hybrid run", "Dense run"))
    api.experiments = [first, chosen]
    at = ui.open_page("experiments", experiment=chosen.id)
    api.experiments = [first]
    at.button(key="delete-experiment").click().run()
    assert f"/experiments/{first.id}" not in deleted(api)


def test_question(api, monkeypatch):
    at = ui.open_page("datasets")
    ui.by_label(at.selectbox, "Question to delete").select_index(2).run()
    # Deleting the first question elsewhere renumbers the rest, and the numbers are part of the options.
    monkeypatch.setattr(ui, "QUESTIONS", ui.QUESTIONS[1:])
    at.button(key="delete-question").click().run()
    assert f"/datasets/{api.dataset.id}/questions/{ui.QUESTIONS[0].id}" not in deleted(api)
