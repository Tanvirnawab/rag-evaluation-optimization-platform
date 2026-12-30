"""All pages run in Streamlit's own test harness against a fake API built from the contract types."""

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid5

import httpx
import pytest
import streamlit as st
from pydantic import TypeAdapter
from streamlit.testing.v1 import AppTest

from rageval.contracts import (
    GENERATION_METRICS,
    LOWER_IS_BETTER,
    RETRIEVAL_METRICS,
    AgentDiagnosis,
    AggregateMetric,
    Answer,
    Chunk,
    ChunkingConfig,
    CompareRequest,
    ComparisonOut,
    DatasetCreate,
    DatasetOut,
    DiagnosticReport,
    DocumentOut,
    DocumentText,
    ErrorOut,
    Evidence,
    ExperimentCreate,
    ExperimentOut,
    ExperimentSummary,
    Finding,
    GenerationConfig,
    GoldSpan,
    HealthOut,
    LatencySummary,
    MetricComparison,
    MetricScore,
    PipelineConfig,
    PipelineCreate,
    PipelineOut,
    PipelineOutput,
    PlaygroundRequest,
    Question,
    QuestionResult,
    QuestionsImport,
    ResultOut,
    RetrievalConfig,
    RetrievedChunk,
    StageTimings,
    question_set_hash,
)
from ui import client
from ui.common import esc

APP = str(Path(__file__).parents[2] / "ui" / "app.py")
PAGES = ["overview", "datasets", "pipelines", "experiments", "compare", "diagnostics"]
NOW = datetime(2026, 1, 5, 9, 30, tzinfo=UTC)
HOSTILE = "<script>alert(1)</script> ![x](http://evil.test/p.png) **bold** :red[red] $x^2$ :smile:"

LEAVE = (
    "Permanent employees receive 27 days of paid annual leave per calendar year. "
    "Up to 6 unused days carry over into the next year, but carried days expire on 31 March."
)
CLAIM = "A warranty claim starts with form W-12, signed by the client."
LEAVE_DOCUMENT = f"{LEAVE:<900}{CLAIM}\n{HOSTILE}"
DENSE = PipelineConfig()
HYBRID = PipelineConfig(
    chunking=ChunkingConfig(chunk_size=400, chunk_overlap=50),
    retrieval=RetrievalConfig(mode="hybrid", rerank=True),
)
WIDER = HYBRID.model_copy(update={"retrieval": RetrievalConfig(mode="hybrid", rerank=True, top_k=8)})
PAID = PipelineConfig(generation=GenerationConfig(provider="openai", model="gpt-4o-mini"))


def uid(name: str) -> UUID:
    return uuid5(UUID(int=0), name)


def _questions() -> list[Question]:
    leave = str(uid("leave-policy"))
    texts = [
        ("How many days of annual leave do employees get?", "27 days per calendar year.", (0, 76)),
        ("When do carried days expire?", "On 31 March.", (77, len(LEAVE))),
        ("Which form starts a warranty claim?", "Form W-12.", (900, 900 + len(CLAIM))),
        (HOSTILE, None, None),
        ("Who signs a travel request over 2,000 euros?", "The department head.", (0, 40)),
    ]
    return [
        Question(
            id=str(uid(text)),
            text=text,
            reference_answer=reference,
            gold=[GoldSpan(document_id=leave, start=span[0], end=span[1])] if span else [],
        )
        for text, reference, span in texts
    ]


QUESTIONS = _questions()


def make_output(provider="mock", *, cites=(1,)) -> PipelineOutput:
    document = str(uid("leave-policy"))
    chunks = [
        RetrievedChunk(
            rank=1,
            score=0.812,
            chunk=Chunk(document_id=document, index=0, text=LEAVE, start=0, end=len(LEAVE)),
        ),
        RetrievedChunk(
            rank=2, score=0.533, chunk=Chunk(document_id="gone", index=4, text=HOSTILE, start=10, end=99)
        ),
    ]
    text = f"Employees get 27 days of paid annual leave per calendar year [1]. {HOSTILE}"
    answer = Answer(
        text=text,
        citations=list(cites),
        provider=provider,
        model="mock",
        prompt_tokens=310,
        completion_tokens=42,
    )
    timings = StageTimings(embed_ms=12.4, search_ms=6.1, rerank_ms=48.0, generate_ms=1.9)
    return PipelineOutput(retrieved=chunks, answer=answer, timings=timings)


def make_results(judge="heuristic") -> list[ResultOut]:
    rows = []
    for number, question in enumerate(QUESTIONS):
        if number == 4:
            result = QuestionResult(
                question_id=question.id, error="ResponseHandlingException: search timed out"
            )
            rows.append(ResultOut(question=question, result=result))
            continue
        good = [1.0, 0.6, 0.0, 0.0][number]
        scores = []
        for name in (*RETRIEVAL_METRICS, *GENERATION_METRICS):
            provider = "exact" if name in RETRIEVAL_METRICS or name == "citation_accuracy" else judge
            value, detail = (1 - good if name in LOWER_IS_BETTER else good), None
            if provider == "exact" and not question.gold:
                value, detail = None, "no gold evidence"
            if name == "answer_correctness" and not question.reference_answer:
                value, detail = None, "no reference answer"
            scores.append(MetricScore(name=name, value=value, provider=provider, detail=detail))
        output = make_output(cites=(1, 7) if number == 1 else (1,))
        rows.append(
            ResultOut(
                question=question,
                result=QuestionResult(question_id=question.id, output=output, scores=scores),
            )
        )
    return rows


def make_summary(shift=0.0, judge="heuristic", paid=False) -> ExperimentSummary:
    base = {
        "recall_at_k": 0.70,
        "precision_at_k": 0.31,
        "mrr": 0.62,
        "ndcg_at_k": 0.64,
        "faithfulness": 0.78,
        "answer_relevancy": 0.71,
        "answer_correctness": 0.44,
        "citation_accuracy": 0.58,
        "hallucination": 0.21,
    }
    metrics = {}
    for name, value in base.items():
        exact = name in RETRIEVAL_METRICS or name == "citation_accuracy"
        provider = "exact" if exact else judge
        if name == "hallucination" and judge == "ragas":
            provider = "deepeval"
        signed = -shift if name in LOWER_IS_BETTER else shift
        n = 3 if exact or name == "answer_correctness" else 4
        metrics[name] = AggregateMetric(mean=value + signed, n=n, provider=provider)
    if shift == 0:
        metrics["answer_correctness"] = AggregateMetric(mean=None, n=0, provider=judge)
    stages = {
        "embed_ms": 12.4,
        "search_ms": 6.1,
        "rerank_ms": 480 * shift,
        "generate_ms": 900.0 if paid else 1.9,
    }
    return ExperimentSummary(
        question_count=5,
        failed_count=1,
        metrics=metrics,
        latency=LatencySummary(
            p50_ms=sum(stages.values()), p95_ms=sum(stages.values()) * 2, stage_mean_ms=stages
        ),
        cost_usd=0,
        prompt_tokens=1240,
        completion_tokens=168,
    )


def make_experiment(
    name, config, status="completed", summary=None, version=1, age=0, **extra
) -> ExperimentOut:
    done = {"queued": 0, "running": 2, "failed": 5, "completed": 5}[status]
    fields = {
        "id": uid(name),
        "name": name,
        "dataset_id": uid("dataset"),
        "dataset_name": "Halden Robotics (sample)",
        "dataset_version": version,
        "question_set_hash": question_set_hash(QUESTIONS),
        "pipeline_id": uid("pipeline"),
        "pipeline_name": "Dense baseline" if config == DENSE else "Hybrid + rerank",
        "config": config,
        "config_hash": config.config_hash(),
        "status": status,
        "progress_done": done,
        "progress_total": 5,
        "error": None,
        "summary": summary,
        "created_at": NOW - timedelta(minutes=age),
        "started_at": None if status == "queued" else NOW,
        "finished_at": NOW + timedelta(minutes=1) if status in ("completed", "failed") else None,
    }
    return ExperimentOut(**fields | extra)


def make_comparison(experiments: list[ExperimentOut]) -> ComparisonOut:
    rows = []
    for name in (*RETRIEVAL_METRICS, *GENERATION_METRICS, "latency_p50_ms", "latency_p95_ms", "cost_usd"):
        values, providers = {}, {}
        for e in experiments:
            metric = e.summary.metrics.get(name)
            other = {
                "latency_p50_ms": e.summary.latency.p50_ms,
                "latency_p95_ms": e.summary.latency.p95_ms,
                "cost_usd": e.summary.cost_usd,
            }
            values[e.id] = metric.mean if metric else other[name]
            providers[e.id] = metric.provider if metric else "exact"
        reason = None
        if len({e.dataset_version for e in experiments}) > 1:
            reason = "The dataset version differs."
        elif None in values.values():
            reason = "A value is missing."
        best = (min if name in LOWER_IS_BETTER else max)(values.values()) if reason is None else None
        rows.append(
            MetricComparison(
                metric=name,
                lower_is_better=name in LOWER_IS_BETTER,
                values=values,
                providers=providers,
                best=[i for i, v in values.items() if reason is None and v == best],
                comparable=reason is None,
                reason=reason,
            )
        )
    return ComparisonOut(experiments=experiments, metrics=rows)


FINDING = Finding(
    code="low_recall",
    severity="high",
    title="Half of the evidence is not retrieved",
    explanation="Recall@k is 0.700, below the threshold of 0.800.",
    recommendation="Use hybrid search with reranking.",
    evidence=[
        Evidence(
            metric="recall_at_k", value=0.7, threshold=0.8, question_ids=[QUESTIONS[2].id, QUESTIONS[3].id]
        ),
        Evidence(metric="faithfulness", value=0.78),
    ],
    suggested_config=WIDER,
)
MINOR = Finding(
    code="slow_rerank",
    severity="low",
    title="Reranking takes most of the time",
    explanation="Rerank time is 48 ms of 68 ms.",
    recommendation="Use a smaller candidate pool.",
    evidence=[Evidence(metric="rerank_ms", value=48)],
)


class FakeApi:
    """Holds the state, validates each request body with the contract and records it."""

    def __init__(self, *, filled: bool) -> None:
        self.calls: list[tuple[str, str, object]] = []
        self.down = False
        self.fail: dict[tuple[str, str], tuple[int, ErrorOut]] = {}
        self.health = HealthOut(
            status="ok",
            components={"postgres": {"ok": True}, "qdrant": {"ok": True}},
            llm_configured=False,
            judge="heuristic",
        )
        self.agent = AgentDiagnosis(available=False, reason="No LLM API key is configured.")
        self.findings = [FINDING, MINOR]
        self.dataset = DatasetOut(
            id=uid("dataset"),
            name="Halden Robotics (sample)",
            description="Fictional company documents",
            version=1,
            document_count=2,
            question_count=5,
            created_at=NOW,
        )
        self.documents = [
            DocumentOut(id=uid("leave-policy"), title="leave-policy", char_count=2140, created_at=NOW),
            DocumentOut(id=uid("odd"), title="![x](http://evil.test/p.png)", char_count=99, created_at=NOW),
        ]
        self.datasets, self.pipelines, self.experiments = [], [], []
        if filled:
            self.datasets = [self.dataset]
            self.pipelines = [
                self._pipeline("Hybrid + rerank", HYBRID),
                self._pipeline("Dense baseline", DENSE),
            ]
            self.experiments = [
                make_experiment("Queued run", HYBRID, "queued", age=1),
                make_experiment("Running run", DENSE, "running", age=2),
                make_experiment("Hybrid run", HYBRID, summary=make_summary(0.1), age=3),
                make_experiment("Dense run", DENSE, summary=make_summary(), age=4),
                make_experiment("LLM run", PAID, summary=make_summary(0.05, "ragas", True), version=2, age=5),
                make_experiment("Broken run", DENSE, "failed", age=6, error="5 questions in a row failed"),
            ]

    def _pipeline(self, name, config) -> PipelineOut:
        return PipelineOut(
            id=uid(name), name=name, config=config, config_hash=config.config_hash(), created_at=NOW
        )

    def sent(self, method: str, path: str) -> list:
        return [body for m, p, body in self.calls if (m, p) == (method, path)]

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("refused")
        method, path = request.method, request.url.path.removeprefix("/api/v1")
        is_json = request.headers.get("content-type") == "application/json"
        body = json.loads(request.content) if is_json else request.content
        self.calls.append((method, path, body))
        if (method, path) in self.fail:
            status, error = self.fail[method, path]
            return httpx.Response(status, content=error.model_dump_json())
        return self._route(method, path.strip("/").split("/"), body, request)

    def _route(self, method, parts, body, request) -> httpx.Response:
        def ok(kind, value, status=200):
            return httpx.Response(status, content=TypeAdapter(kind).dump_json(value))

        if method == "DELETE":
            return httpx.Response(204)
        match method, parts:
            case "GET", ["health"]:
                return ok(HealthOut, self.health, 200 if self.health.status == "ok" else 503)
            case "GET", ["datasets"]:
                return ok(list[DatasetOut], self.datasets)
            case "POST", ["datasets", "sample"]:
                self.datasets = [self.dataset]
                return ok(DatasetOut, self.dataset, 201)
            case "POST", ["datasets"]:
                sent = DatasetCreate.model_validate(body)
                return ok(DatasetOut, self.dataset.model_copy(update={"name": sent.name}), 201)
            case "GET", ["datasets", _, "documents"]:
                return ok(list[DocumentOut], self.documents)
            case "GET", ["datasets", _, "documents", document_id]:
                found = next((d for d in self.documents if str(d.id) == document_id), None)
                if found:
                    return ok(DocumentText, DocumentText(**found.model_dump(), text=LEAVE_DOCUMENT))
            case "POST", ["datasets", _, "documents"]:
                return ok(list[DocumentOut], self.documents[:1], 201)
            case "GET", ["datasets", _, "questions"]:
                return ok(list[Question], QUESTIONS)
            case "POST", ["datasets", _, "questions"]:
                QuestionsImport.model_validate(body)
                return ok(list[Question], QUESTIONS[:1], 201)
            case "GET", ["pipelines"]:
                return ok(list[PipelineOut], self.pipelines)
            case ("POST", ["pipelines"]) | ("PUT", ["pipelines", _]):
                sent = PipelineCreate.model_validate(body)
                return ok(
                    PipelineOut, self._pipeline(sent.name, sent.config), 201 if method == "POST" else 200
                )
            case "GET", ["experiments"]:
                return ok(list[ExperimentOut], self.experiments)
            case "POST", ["experiments"]:
                sent = ExperimentCreate.model_validate(body)
                started = make_experiment(sent.name, DENSE, "queued")
                self.experiments = [started, *self.experiments]
                return ok(ExperimentOut, started, 202)
            case "GET", ["experiments", experiment_id, "results"]:
                judge = "ragas" if experiment_id == str(uid("LLM run")) else "heuristic"
                offset = int(request.url.params["offset"])
                return ok(list[ResultOut], make_results(judge)[offset:])
            case _, ["experiments", experiment_id, "diagnostics"]:
                agent = self.agent if method == "POST" else None
                report = DiagnosticReport(experiment_id=experiment_id, findings=self.findings, agent=agent)
                return ok(DiagnosticReport, report)
            case "POST", ["compare", *rest]:
                by_id = {e.id: e for e in self.experiments}
                chosen = [by_id[i] for i in CompareRequest.model_validate(body).experiment_ids]
                if rest:
                    return httpx.Response(200, text="report as " + request.url.params["format"])
                return ok(ComparisonOut, make_comparison(chosen))
            case "POST", ["playground", "query"]:
                PlaygroundRequest.model_validate(body)
                return ok(PipelineOutput, make_output())
        return httpx.Response(404, content=ErrorOut(code="not_found", message="Not found.").model_dump_json())


@pytest.fixture
def api(monkeypatch):
    return _install(monkeypatch, FakeApi(filled=True))


@pytest.fixture
def empty_api(monkeypatch):
    return _install(monkeypatch, FakeApi(filled=False))


def _install(monkeypatch, fake: FakeApi) -> FakeApi:
    http = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(fake.handle))
    monkeypatch.setattr(client, "_http", lambda: http)
    st.cache_data.clear()
    return fake


def open_page(name: str, **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    if name != "overview":
        at.switch_page(f"views/{name}.py").run()
    assert not at.exception, at.exception
    return at


def by_label(widgets, label: str):
    return next(w for w in widgets if w.label == label)


def click(at: AppTest, label: str) -> AppTest:
    by_label(at.button, label).click().run()
    assert not at.exception, at.exception
    return at


def plain(text: str) -> str:
    return text.replace("\\", "").replace("\u200b", "")


def text_of(at: AppTest) -> str:
    """Everything the reader sees outside of tables."""
    kinds = (at.markdown, at.caption, at.text, at.error, at.info, at.warning, at.success, at.subheader)
    return plain("\n".join(str(e.value) for kind in kinds for e in kind))


def tables(at: AppTest) -> str:
    return "\n".join(frame.value.to_csv(index=False) for frame in at.dataframe)


# --- Every page ---


@pytest.mark.parametrize("name", PAGES)
def test_page_opens_with_data(api, name):
    at = open_page(name)
    assert at.title[0].value.lower() == name
    assert not at.error


@pytest.mark.parametrize("name", PAGES)
def test_page_opens_without_data(empty_api, name):
    at = open_page(name)
    assert not at.error
    hints = {
        "overview": "Load the sample dataset",
        "datasets": "no datasets yet",
        "pipelines": "no pipelines yet",
        "experiments": "no experiments yet",
        "compare": "needs 2 completed experiments",
        "diagnostics": "need a completed experiment",
    }
    assert hints[name] in text_of(at)


@pytest.mark.parametrize("name", PAGES)
def test_page_says_what_to_start_when_the_api_is_down(api, name):
    api.down = True
    at = open_page(name)
    assert len(at.error) == 1
    message = plain(at.error[0].value)
    assert "cannot reach the API" in message
    assert "docker compose up -d" in message
    assert "Traceback" not in message


@pytest.mark.parametrize("name", PAGES)
def test_untrusted_text_is_never_live_markup(api, name):
    at = open_page(name)
    for element in (*at.markdown, *at.caption, *at.error, *at.warning, *at.success, *at.expander):
        value = element.label if hasattr(element, "label") else element.value
        assert "![x](" not in value
        assert "<script>" not in value
        assert ":red[" not in value
    source = Path(APP).parent
    code = "".join(p.read_text(encoding="utf-8") for p in source.rglob("*.py"))
    assert "unsafe_allow_html" not in code
    assert "st.table(" not in code


def test_escape_leaves_the_words_and_disarms_the_markup():
    escaped = esc(f"{HOSTILE}\nhttps://evil.test www.evil.test")
    assert plain(escaped) == f"{HOSTILE} https://evil.test www.evil.test"
    assert not re.search(r"(?<!\\)[!-/:-@\[\]-`{-~]", escaped)
    for live in (":red", ":smile:", "https://", "www.evil", "\n"):
        assert live not in escaped.replace("\\", "")


# --- Overview ---


def test_overview_loads_the_sample_and_names_the_next_step(empty_api):
    at = click(open_page("overview"), "Load the sample dataset")
    assert empty_api.sent("POST", "/datasets/sample")
    assert "is ready. Next, create a pipeline." in text_of(at)
    assert "Next step: create a pipeline" in text_of(at)


def test_overview_labels_each_score_and_explains_missing_ones(api):
    at = open_page("overview")
    rows = at.dataframe[0].value.set_index("Experiment")
    assert rows.loc["Hybrid run", "Faithfulness"] == "0.880 (heuristic)"
    assert rows.loc["LLM run", "Faithfulness"] == "0.830 (ragas)"
    assert rows.loc["Running run", "Recall@k"] == "n/a (still running)"
    assert rows.loc["Broken run", "Recall@k"] == "n/a (run failed)"
    assert "These are not LLM judgements" in text_of(at)


def test_overview_shows_a_broken_component(api):
    components = {"postgres": {"ok": True}, "qdrant": {"ok": False, "detail": "ConnectError"}}
    api.health = HealthOut(status="degraded", components=components, llm_configured=True, judge="live")
    text = text_of(open_page("overview"))
    assert "Not reachable" in text
    assert "ConnectError" in text


# --- Datasets ---


def test_create_dataset_sends_the_form(api):
    at = open_page("datasets")
    by_label(at.text_input, "Name").input("Handbook")
    by_label(at.text_input, "Description (optional)").input("HR texts")
    at = click(at, "Create dataset")
    assert api.sent("POST", "/datasets") == [{"name": "Handbook", "description": "HR texts"}]
    assert "Created Handbook" in text_of(at)


def test_an_empty_name_is_caught_before_sending(api):
    at = click(open_page("datasets"), "Create dataset")
    assert not api.sent("POST", "/datasets")
    assert "name: String should have at least 1 character" in plain(at.error[0].value)


def test_server_validation_details_are_shown_in_plain_words(api):
    path = f"/datasets/{uid('dataset')}/questions"
    field = {"field": "body.questions.3.evidence.0.quote", "message": "The quote does not occur."}
    error = ErrorOut(code="validation_error", message="The request is not valid.", details=[field])
    api.fail["POST", path] = (422, error)
    at = open_page("datasets")
    content = json.dumps({"questions": [{"text": "Why?"}]}).encode()
    by_label(at.file_uploader, "Import questions (JSON)").set_value(("q.json", content, "application/json"))
    message = plain(click(at, "Import").error[0].value)
    assert "The request is not valid." in message
    assert "questions › item 4 › evidence › item 1 › quote: The quote does not occur." in message


def test_question_import_sends_the_contract_body(api):
    at = open_page("datasets")
    question = {
        "text": "Why?",
        "reference_answer": "Because.",
        "evidence": [{"document": "leave-policy", "quote": "27"}],
    }
    upload = ("q.json", json.dumps({"questions": [question]}).encode(), "application/json")
    by_label(at.file_uploader, "Import questions (JSON)").set_value(upload)
    click(at, "Import")
    assert api.sent("POST", f"/datasets/{uid('dataset')}/questions") == [{"questions": [question]}]


def test_question_import_rejects_broken_json_without_sending(api):
    at = open_page("datasets")
    by_label(at.file_uploader, "Import questions (JSON)").set_value(("q.json", b"{oops", "application/json"))
    at = click(at, "Import")
    assert "Nothing was sent" in plain(at.error[0].value)
    assert not api.sent("POST", f"/datasets/{uid('dataset')}/questions")


def test_upload_sends_every_file(api):
    at = open_page("datasets")
    files = [("a.md", b"alpha", "text/markdown"), ("b.txt", b"beta", "text/plain")]
    by_label(at.file_uploader, "Upload documents").set_value(files)
    click(at, "Add to dataset")
    body = api.sent("POST", f"/datasets/{uid('dataset')}/documents")[0]
    assert body.count(b'name="files"') == 2
    assert b'filename="a.md"' in body
    assert b"beta" in body


def test_deleting_a_dataset_says_what_else_goes_and_needs_a_second_click(api):
    at = open_page("datasets")
    assert not [c for c in api.calls if c[0] == "DELETE"]
    warning = next(plain(w.value) for w in at.warning if "search index" in w.value)
    assert "2 documents, 5 questions" in warning
    assert "6 experiment(s)" in warning
    at.button(key=f"delete-dataset-{uid('dataset')}").click().run()
    assert ("DELETE", f"/datasets/{uid('dataset')}", b"") in api.calls


def test_document_text_is_loaded_when_opened_and_stays_literal(api):
    path = f"/datasets/{uid('dataset')}/documents/{uid('leave-policy')}"
    at = open_page("datasets")
    assert not api.sent("GET", path)
    picker = by_label(at.selectbox, "Open a document")
    assert picker.value is None
    picker.select(api.documents[0]).run()
    assert not at.exception
    assert len(api.sent("GET", path)) == 1
    assert LEAVE_DOCUMENT in [t.value for t in at.text]
    assert any("raises the dataset version" in w.value for w in at.warning)


# --- Pipelines ---


def test_new_pipeline_sends_every_config_field(api):
    at = open_page("pipelines")
    next(w for w in at.text_input if w.label == "Name" and not w.value).input("Tuned")
    at.selectbox(key="new-embedding_model").select("sentence-transformers/all-MiniLM-L6-v2")
    at.selectbox(key="new-strategy").select("sentence")
    at.number_input(key="new-chunk_size").set_value(600)
    at.number_input(key="new-chunk_overlap").set_value(60)
    at.selectbox(key="new-mode").select("hybrid")
    at.number_input(key="new-top_k").set_value(8)
    at.number_input(key="new-candidate_k").set_value(40)
    at.checkbox(key="new-rerank").check()
    at.selectbox(key="new-provider").select("openai")
    at.text_input(key="new-model").input("my-model")
    at.number_input(key="new-temperature").set_value(0.5)
    at.number_input(key="new-max_tokens").set_value(256)
    click(at, "Create pipeline")
    config = {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "chunking": {"strategy": "sentence", "chunk_size": 600, "chunk_overlap": 60},
        "retrieval": {
            "mode": "hybrid",
            "top_k": 8,
            "candidate_k": 40,
            "rerank": True,
            "reranker_model": "Xenova/ms-marco-MiniLM-L-6-v2",
        },
        "generation": {"provider": "openai", "model": "my-model", "temperature": 0.5, "max_tokens": 256},
    }
    assert api.sent("POST", "/pipelines") == [{"name": "Tuned", "config": config}]


def test_config_limits_come_from_the_contract(api):
    at = open_page("pipelines")
    size = at.number_input(key="new-chunk_size")
    assert (size.min, size.max, size.value) == (100, 8000, 800)
    by_label(at.text_input, "Name").input("x")
    next(w for w in at.text_input if w.label == "Name" and not w.value).input("Bad")
    at.number_input(key="new-chunk_overlap").set_value(700)
    at = click(at, "Create pipeline")
    assert "chunk_overlap must be at most half of chunk_size" in plain(at.error[0].value)
    assert not api.sent("POST", "/pipelines")


def test_edit_starts_from_the_saved_values(api):
    at = open_page("pipelines")
    key = f"edit-{uid('Hybrid + rerank')}-{HYBRID.config_hash()}"
    assert at.number_input(key=f"{key}-chunk_size").value == 400
    at.number_input(key=f"{key}-top_k").set_value(7)
    click(at, "Save changes")
    sent = api.sent("PUT", f"/pipelines/{uid('Hybrid + rerank')}")[0]
    assert sent["name"] == "Hybrid + rerank"
    assert sent["config"]["retrieval"]["top_k"] == 7
    assert sent["config"]["retrieval"]["rerank"] is True


def test_name_conflict_shows_the_server_message(api):
    message = "A pipeline named 'Tuned' exists."
    api.fail["POST", "/pipelines"] = (409, ErrorOut(code="conflict", message=message))
    at = open_page("pipelines")
    next(w for w in at.text_input if w.label == "Name" and not w.value).input("Tuned")
    assert message in plain(click(at, "Create pipeline").error[0].value)


def test_playground_shows_answer_citations_and_timings(api):
    at = open_page("pipelines")
    at.text_area[0].input("How many days?")
    at = click(at, "Ask")
    sent = api.sent("POST", "/playground/query")[0]
    assert sent["question"] == "How many days?"
    assert sent["config"] == HYBRID.model_dump(mode="json")
    text = text_of(at)
    assert "Employees get 27 days" in text
    assert "Mock (extracts text, no LLM)" in text
    assert "total 68 ms" in text
    labels = [plain(e.label) for e in at.expander]
    assert any("1. leave-policy" in label and "cited" in label for label in labels)
    assert any("a deleted document" in label for label in labels)


# --- Experiments ---


def test_start_experiment_sends_the_form(api):
    at = open_page("experiments")
    by_label(at.text_input, "Name").input("Try 1")
    at = click(at, "Start")
    expected = {
        "name": "Try 1",
        "dataset_id": str(uid("dataset")),
        "pipeline_id": str(uid("Hybrid + rerank")),
    }
    assert api.sent("POST", "/experiments") == [expected]
    assert at.selectbox(key="experiment").value == uid("Try 1")


def test_running_and_queued_experiments_show_progress(api):
    at = open_page("experiments")
    bars = [(plain(p.text), p.value) for p in at.get("progress")]
    assert bars[0] == ("Running run: running, 2 of 5 questions done", 40)
    assert "Queued run: queued" in bars[1][0]


def test_summary_marks_heuristics_and_never_shows_a_missing_value_as_zero(api):
    at = open_page("experiments", experiment=uid("Dense run"))
    tiles = {m.label: m.value for m in at.metric}
    assert tiles["Recall@k"] == "0.700"
    assert tiles["Answer correctness"] == "n/a"
    text = text_of(at)
    assert "Heuristic, not LLM-judged" in text
    assert ", LLM-judged" not in text.replace("Heuristic, not LLM-judged", "")
    assert "No value: no question had a value" in text
    assert "Scored 4 of 5" in text


def test_unpriced_llm_run_has_no_cost(api):
    at = open_page("experiments", experiment=uid("LLM run"))
    assert by_label(at.metric, "Cost").value == "n/a"
    assert "LLM prices not set" in text_of(at)
    assert "RAGAS, LLM-judged" in text_of(at)


def test_question_details_show_gold_chunks_and_reasons(api):
    at = open_page("experiments", experiment=uid("Dense run"))
    text = text_of(at)
    assert "leave-policy, characters 0 to 76: **100% inside the chunk at rank 1**" in text
    assert "Permanent employees receive 27 days of paid annual leave per calendar year" in text
    picker = by_label(at.selectbox, "Open a question")
    picker.select(QUESTIONS[1].id).run()
    assert "The answer cites 7, which was not retrieved." in text_of(at)
    by_label(at.selectbox, "Open a question").select(QUESTIONS[2].id).run()
    end = 900 + len(CLAIM)
    assert f"characters 900 to {end}: **not in the retrieved chunks**" in text_of(at)
    assert CLAIM in [t.value for t in at.text]
    by_label(at.selectbox, "Open a question").select(QUESTIONS[3].id).run()
    assert "None given, so retrieval cannot be scored" in text_of(at)
    assert "no gold evidence" in tables(at)


def test_gold_text_is_loaded_only_for_the_open_question(api):
    path = f"/datasets/{uid('dataset')}/documents/{uid('leave-policy')}"
    at = open_page("experiments", experiment=uid("Dense run"))
    assert len(api.sent("GET", path)) == 1
    by_label(at.selectbox, "Open a question").select(QUESTIONS[3].id).run()
    assert len(api.sent("GET", path)) == 1


@pytest.mark.parametrize("listed", [False, True])
def test_gold_evidence_says_when_its_document_was_deleted(api, listed):
    if listed:  # deleted between the list request and the text request
        error = ErrorOut(code="not_found", message="Not found.")
        api.fail["GET", f"/datasets/{uid('dataset')}/documents/{uid('leave-policy')}"] = (404, error)
    else:
        api.documents = []
    at = open_page("experiments", experiment=uid("Dense run"))
    assert not at.error
    assert "This document has since been deleted" in text_of(at)


def test_gold_evidence_without_a_quote_shows_the_whole_document(api, monkeypatch):
    whole = QUESTIONS[0].model_copy(update={"gold": [GoldSpan(document_id=str(uid("leave-policy")))]})
    monkeypatch.setitem(globals(), "QUESTIONS", [whole, *QUESTIONS[1:]])
    at = open_page("experiments", experiment=uid("Dense run"))
    assert "leave-policy, whole document: **retrieved at rank 1**" in text_of(at)
    assert LEAVE_DOCUMENT in [t.value for t in at.text]


def test_failed_question_shows_its_error(api):
    at = open_page("experiments", experiment=uid("Dense run"))
    by_label(at.radio, "Show").set_value("Failed").run()
    assert not at.exception
    assert "This question failed" in text_of(at)
    assert "search timed out" in text_of(at)
    assert "✗ Failed" in tables(at)


def test_worst_questions_come_first_and_unscored_ones_are_left_out(api):
    at = open_page("experiments", experiment=uid("Dense run"))
    by_label(at.radio, "Show").set_value("Worst 10").run()
    assert "2 question(s) without a value for Recall@k are left out" in text_of(at)
    assert list(at.dataframe[1].value["#"]) == [3, 2, 1]
    by_label(at.selectbox, "Rank by").select("hallucination").run()
    assert list(at.dataframe[1].value["#"]) == [3, 4, 2, 1]


def test_failed_experiment_shows_why(api):
    at = open_page("experiments", experiment=uid("Broken run"))
    assert "The experiment failed." in text_of(at)
    assert "5 questions in a row failed" in text_of(at)


# --- Compare ---


def test_compare_shows_winners_providers_and_config_differences(api):
    at = open_page("compare")
    metrics = at.dataframe[1].value.set_index("Metric")
    assert len(metrics) == 12
    assert metrics.loc["Recall@k", "A"] == "★ 0.800"
    assert metrics.loc["Recall@k", "B"] == "0.700"
    assert metrics.loc["Hallucination", "A"] == "★ 0.110"
    assert metrics.loc["Faithfulness", "Scored by"] == "Heuristic, not LLM-judged"
    assert metrics.loc["Answer correctness", "B"] == "n/a"
    assert "A value is missing." in metrics.loc["Answer correctness", "Note"]
    assert "retrieval.mode" in set(at.dataframe[2].value["Setting"])
    assert len(at.get("plotly_chart")) == 11


def test_rows_that_are_not_comparable_have_a_reason_and_no_chart(api):
    at = open_page("compare")
    at.multiselect[0].set_value([uid("Dense run"), uid("LLM run")]).run()
    assert not at.exception
    metrics = at.dataframe[1].value.set_index("Metric")
    assert "★" not in metrics.to_csv()
    assert not at.get("plotly_chart")
    assert text_of(at).count("Not comparable: The dataset version differs.") == 12
    assert metrics.loc["Faithfulness", "Scored by"] == "A: Heuristic, not LLM-judged; B: RAGAS, LLM-judged"
    assert metrics.loc["Cost", "B"] == "n/a"


def test_report_is_downloaded_in_the_chosen_format(api):
    at = open_page("compare")
    chosen = [str(uid("Hybrid run")), str(uid("Dense run"))]
    for file_format in ("md", "json", "csv"):
        by_label(at.radio, "Format").set_value(file_format).run()
        assert not at.exception
        assert at.get("download_button")
    assert api.sent("POST", "/compare/report")[-1] == {"experiment_ids": chosen}


# --- Diagnostics ---


def test_findings_show_severity_evidence_and_threshold(api):
    at = open_page("diagnostics")
    text = text_of(at)
    assert "High severity" in text
    assert "Low severity" in text
    evidence = at.dataframe[0].value.set_index("Metric")
    assert evidence.loc["Recall@k", "Threshold"] == "0.800"
    assert evidence.loc["Faithfulness", "Scored by"] == "Heuristic, not LLM-judged"


def test_affected_question_opens_on_the_experiments_page(api):
    at = open_page("diagnostics")
    by_label(at.selectbox, "Affected questions (2)").select(QUESTIONS[3].id).run()
    at = click(at, "Open question")
    assert at.title[0].value == "Experiments"
    assert at.selectbox(key="experiment").value == uid("Hybrid run")
    assert by_label(at.selectbox, "Open a question").value == QUESTIONS[3].id


def test_suggested_config_becomes_a_pipeline(api):
    api.experiments = [e for e in api.experiments if e.name == "Dense run"]
    at = click(open_page("diagnostics"), "Create pipeline from the suggested config")
    expected = {"name": "Dense baseline + low_recall", "config": WIDER.model_dump(mode="json")}
    assert api.sent("POST", "/pipelines") == [expected]
    assert "Run it in Experiments" in text_of(at)


def test_agent_runs_only_on_request_and_shows_why_it_is_unavailable(api):
    path = f"/experiments/{uid('Hybrid run')}/diagnostics"
    at = open_page("diagnostics")
    assert not api.sent("POST", path)
    at = click(at, "Ask the LLM agent")
    assert len(api.sent("POST", path)) == 1
    assert not at.error
    assert "The LLM agent is not available" in text_of(at)
    assert "No LLM API key is configured." in text_of(at)


def test_agent_answer_shows_rejected_claims(api):
    api.agent = AgentDiagnosis(
        available=True,
        summary="Retrieval is the bottleneck. " + HOSTILE,
        recommendations=["Try hybrid search."],
        cited_metrics={"recall_at_k": 0.8},
        rejected_claims=["faithfulness = 0.99"],
    )
    at = click(open_page("diagnostics"), "Ask the LLM agent")
    text = text_of(at)
    assert "1 claim(s) rejected" in text
    assert "faithfulness = 0.99" in text
    assert "Try hybrid search." in text
