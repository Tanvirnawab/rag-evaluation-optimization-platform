"""The real RAGAS and DeepEval libraries against a local stub server.

This proves the wiring: requests go to the configured server with the configured key and models, answers are
read back into the right metric and direction, and every failure becomes None. The stub's verdicts are
scripted, so nothing here says anything about the quality of the scores.
"""

import json
import logging
import os
from importlib.util import find_spec
from time import monotonic

import pytest

from rageval.config import Settings
from rageval.contracts import (
    Answer,
    Chunk,
    GoldSpan,
    MetricScore,
    PipelineOutput,
    Question,
    RetrievedChunk,
    StageTimings,
)
from rageval.evaluation.generation import build_judge, live_judge_available
from tests.stub_llm import StubLLM

pytestmark = [
    pytest.mark.judges,
    pytest.mark.skipif(
        not (find_spec("ragas") and find_spec("deepeval")), reason="the judges extra is not installed"
    ),
]

KEY = "settings-key"
LIVE = ("faithfulness", "answer_relevancy", "answer_correctness", "hallucination")
QUESTION = Question(
    id="q",
    text="How long does the drone fly?",
    reference_answer="Forty minutes.",
    gold=[GoldSpan(document_id="d")],
)
OUTPUT = PipelineOutput(
    retrieved=[
        RetrievedChunk(rank=i, score=1, chunk=Chunk(document_id="d", index=i, text="text", start=0, end=4))
        for i in range(1, 5)
    ],
    answer=Answer(text="It flies forty minutes [1].", citations=[1], provider="openai", model="m"),
    timings=StageTimings(),
)


def judge_reply(body: dict) -> str:
    """Answers each prompt of RAGAS and DeepEval in the JSON shape it asks for."""
    prompt = " ".join(message["content"] for message in body["messages"])
    item = {"statement": "s", "reason": "r"}
    if "'verdicts' key" in prompt:  # DeepEval: the answer contradicts one of four chunks
        verdicts = [{"verdict": v, "reason": "r"} for v in ("no", "yes", "yes", "yes")]
        return json.dumps({"verdicts": verdicts})
    if '"TP"' in prompt:  # answer correctness
        return json.dumps({"TP": [item], "FP": [], "FN": [item]})
    if "noncommittal" in prompt:  # answer relevancy
        return json.dumps({"question": "q", "noncommittal": 0})
    if '"verdict"' in prompt:  # faithfulness: one of two statements is supported
        return json.dumps({"statements": [{**item, "verdict": 1}, {**item, "verdict": 0}]})
    return json.dumps({"statements": ["s"]})


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """Both libraries are imported in here, so files they create and .env files they load show up."""
    path = tmp_path_factory.mktemp("cwd")
    (path / ".env").write_text("RAGEVAL_DOTENV_LEAK=1\n")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(path)
        patch.setenv("OPENAI_API_KEY", "environment-key")
        patch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
        yield path


def score(stub: StubLLM, **settings) -> dict[str, MetricScore]:
    values = {"llm_model": "answer-model", "judge_model": "judge-model", "llm_timeout_s": 30} | settings
    judge = build_judge(Settings(_env_file=None, llm_base_url=stub.base_url, llm_api_key=KEY, **values))
    return {s.name: s for s in judge.score(QUESTION, OUTPUT)}


def test_values_providers_and_requests(workdir):
    with StubLLM(judge_reply) as stub:
        scores = score(stub, judge_embedding_model="judge-embedding")
    assert live_judge_available(Settings(_env_file=None, llm_api_key=KEY))
    assert {name: (s.provider, s.detail) for name, s in scores.items()} == {
        "faithfulness": ("ragas", None),
        "answer_relevancy": ("ragas", None),
        "answer_correctness": ("ragas", None),
        "citation_accuracy": ("exact", None),
        "hallucination": ("deepeval", None),
    }
    assert scores["faithfulness"].value == 0.5
    assert scores["answer_relevancy"].value == pytest.approx(1.0)  # all stub embeddings are equal
    # Precision 1, recall 1/2, F1 2/3. RAGAS weighs it 0.75 and the similarity of 1 0.25: 0.5 + 0.25.
    assert scores["answer_correctness"].value == pytest.approx(0.75)
    # One of four chunks contradicted. DeepEval itself reports 0.75, because there higher is better.
    assert scores["hallucination"].value == 0.25

    assert {r.authorization for r in stub.requests} == {f"Bearer {KEY}"}
    models = {(r.path, r.body["model"]) for r in stub.requests}
    assert models == {("/v1/chat/completions", "judge-model"), ("/v1/embeddings", "judge-embedding")}
    # Citation markers are formatting, not claims to verify.
    assert not any("minutes [1]" in json.dumps(r.body) for r in stub.requests)


def test_judge_requests_keep_to_the_rate_limit(workdir):
    times: dict[str, list[float]] = {}

    def reply(body):
        times.setdefault(body["model"], []).append(monotonic())
        return judge_reply(body)

    with StubLLM(reply) as stub:
        scores = score(stub, judge_model="paced-judge", llm_requests_per_minute=300)
    assert all(scores[name].value is not None for name in LIVE)
    sent = sorted(times["paced-judge"])
    assert len(sent) >= 5
    # 300 per minute is one every 0.2 s. Arrival times jitter a little, so only the average is exact.
    assert (sent[-1] - sent[0]) / (len(sent) - 1) >= 0.18


def test_the_answer_model_judges_when_no_judge_model_is_set(workdir):
    with StubLLM(judge_reply) as stub:
        score(stub, judge_model=None)
    chat = {r.body["model"] for r in stub.requests if r.path == "/v1/chat/completions"}
    assert chat == {"answer-model"}


@pytest.mark.parametrize(
    ("failure", "timeout_s"),
    [
        ({"status": 500}, 30),
        ({"status": 401}, 30),
        ({"reply": "garbage"}, 30),
        ({"reply": '{"verdicts": [], "statements": []}'}, 30),
        ({"delay_s": 60}, 0.5),
    ],
    ids=["server error", "bad key", "garbage", "empty lists", "timeout"],
)
def test_failures_become_none(workdir, caplog, failure, timeout_s):
    with StubLLM(**({"reply": judge_reply} | failure)) as stub, caplog.at_level(logging.INFO):
        scores = score(stub, llm_timeout_s=timeout_s)
    live = LIVE
    if failure.get("reply", "").startswith("{"):
        # RAGAS defines answer correctness without any statements as a match, so it is not a failure.
        live = ("faithfulness", "answer_relevancy", "hallucination")
    for name in live:
        assert scores[name].value is None, name
        assert scores[name].provider == ("deepeval" if name == "hallucination" else "ragas")
        assert scores[name].detail
    assert scores["citation_accuracy"].value == 1
    assert KEY not in str(scores) + caplog.text


def test_nothing_retrieved(workdir):
    output = OUTPUT.model_copy(update={"retrieved": []})
    with StubLLM(judge_reply) as stub:
        settings = Settings(_env_file=None, llm_base_url=stub.base_url, llm_api_key=KEY)
        scores = {s.name: s for s in build_judge(settings).score(QUESTION, output)}
    for name in ("faithfulness", "hallucination"):
        assert (scores[name].value, scores[name].detail) == (None, "nothing was retrieved")


def test_no_files_no_dotenv_no_telemetry(workdir):
    with StubLLM(judge_reply) as stub:
        score(stub)
    from deepeval.telemetry import telemetry_opt_out
    from ragas._analytics import do_not_track

    assert [p.name for p in workdir.iterdir()] == [".env"]
    assert "RAGEVAL_DOTENV_LEAK" not in os.environ
    assert telemetry_opt_out()
    assert do_not_track()
