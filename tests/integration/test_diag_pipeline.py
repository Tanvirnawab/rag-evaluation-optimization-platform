"""Two real pipelines on the sample data must get different, fitting diagnoses."""

import json
from pathlib import Path
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from rageval.contracts import Document, GoldSpan, PipelineConfig, Question, QuestionResult
from rageval.diagnostics.rules import diagnose
from rageval.evaluation.aggregate import summarize
from rageval.evaluation.generation import build_judge
from rageval.evaluation.retrieval import score_retrieval
from rageval.rag.index import VectorIndex
from rageval.rag.ingest import parse_document
from rageval.rag.pipeline import RagPipeline

pytestmark = [pytest.mark.integration, pytest.mark.models]

SAMPLE = Path(__file__).parents[2] / "data" / "sample"
DOCUMENTS = [
    Document(id=path.stem, title=path.stem, text=parse_document(path.name, path.read_bytes()))
    for path in sorted((SAMPLE / "documents").glob("*.md"))
]
SENSIBLE = PipelineConfig(chunking={"chunk_size": 400, "chunk_overlap": 50})
BAD = PipelineConfig(
    chunking={"strategy": "fixed", "chunk_size": 100, "chunk_overlap": 0}, retrieval={"top_k": 1}
)


def load_questions():
    texts = {d.id: d.text for d in DOCUMENTS}
    raw = json.loads((SAMPLE / "questions.json").read_text(encoding="utf-8"))["questions"]
    questions = []
    for i, item in enumerate(raw):
        gold = []
        for evidence in item["evidence"]:
            start = texts[evidence["document"]].index(evidence["quote"])
            end = start + len(evidence["quote"])
            gold.append(GoldSpan(document_id=evidence["document"], start=start, end=end))
        questions.append(
            Question(id=str(i), text=item["text"], reference_answer=item["reference_answer"], gold=gold)
        )
    return questions


def test_diagnosis_tells_a_sensible_pipeline_from_a_bad_one(settings, qdrant_prefix):
    questions = load_questions()
    client = QdrantClient(url=settings.qdrant_url, timeout=30)
    index = VectorIndex(client, settings)
    judge = build_judge(settings)
    dataset_id = uuid4()

    def experiment(name, config):
        collection = index.ensure(dataset_id, 1, DOCUMENTS, config)
        assert collection.startswith(qdrant_prefix)
        pipeline = RagPipeline(config, index, settings)
        results = []
        for question in questions:
            output = pipeline.run(collection, question.text)
            scores = score_retrieval(output.retrieved, question.gold, config.retrieval.top_k)
            scores += judge.score(question, output)
            results.append(QuestionResult(question_id=question.id, output=output, scores=scores))
        summary = summarize(results)
        findings = diagnose(config, summary, results, questions)
        print(f"\n{name}:", {metric: round(score.mean, 3) for metric, score in summary.metrics.items()})
        for finding in findings:
            print(f"  {finding.severity} {finding.code}: {finding.explanation} {finding.recommendation}")
        return summary, {finding.code: finding for finding in findings}

    _, sensible = experiment("sensible", SENSIBLE)
    summary, bad = experiment("bad", BAD)
    client.close()

    # Latency depends on what else runs on the machine.
    assert set(sensible) <= {"slow_stage"}
    assert set(bad) - {"slow_stage"} == {"evidence_not_retrieved", "evidence_cut_by_chunks"}
    [recall] = bad["evidence_not_retrieved"].evidence
    assert recall.value == summary.metrics["recall_at_k"].mean < recall.threshold
    assert bad["evidence_not_retrieved"].suggested_config.retrieval.top_k == 5
    assert bad["evidence_cut_by_chunks"].suggested_config.chunking.chunk_size == 200
