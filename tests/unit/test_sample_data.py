import json
from pathlib import Path

from rageval.contracts import QuestionsImport

SAMPLE = Path(__file__).parents[2] / "data" / "sample"


def test_every_quote_occurs_exactly_once_in_its_document():
    documents = {p.stem: p.read_text(encoding="utf-8") for p in (SAMPLE / "documents").glob("*.md")}
    questions = QuestionsImport.model_validate(json.loads((SAMPLE / "questions.json").read_text("utf-8")))
    assert (len(documents), len(questions.questions)) == (12, 40)
    for question in questions.questions:
        assert question.evidence
        for item in question.evidence:
            assert documents[item.document].count(item.quote) == 1, (question.text, item.quote)
