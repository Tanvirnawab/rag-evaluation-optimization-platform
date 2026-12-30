"""Types shared by every module. Owned by the orchestrator: change them here, not in a copy."""

import hashlib
import json
from datetime import datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

EmbeddingModel = Literal["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2"]
RerankerModel = Literal["Xenova/ms-marco-MiniLM-L-6-v2"]
ScoreProvider = Literal["exact", "heuristic", "ragas", "deepeval"]
GenerationProvider = Literal["mock", "openai"]
ExperimentStatus = Literal["queued", "running", "completed", "failed"]
Severity = Literal["high", "medium", "low"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]

RETRIEVAL_METRICS = ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")
GENERATION_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "citation_accuracy",
    "hallucination",
)
LOWER_IS_BETTER = frozenset({"hallucination", "latency_p50_ms", "latency_p95_ms", "cost_usd"})


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Pipeline configuration ---


class ChunkingConfig(Frozen):
    strategy: Literal["fixed", "recursive", "sentence"] = "recursive"
    chunk_size: int = Field(800, ge=100, le=8000, description="Maximum characters per chunk")
    chunk_overlap: int = Field(100, ge=0, le=4000, description="Characters shared by neighbours")

    @model_validator(mode="after")
    def _overlap_leaves_progress(self) -> Self:
        if self.chunk_overlap > self.chunk_size // 2:
            raise ValueError("chunk_overlap must be at most half of chunk_size")
        return self


class RetrievalConfig(Frozen):
    mode: Literal["dense", "hybrid"] = "dense"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(20, ge=1, le=100, description="Pool size for fusion and reranking")
    rerank: bool = False
    reranker_model: RerankerModel = "Xenova/ms-marco-MiniLM-L-6-v2"

    @model_validator(mode="after")
    def _pool_covers_top_k(self) -> Self:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")
        return self


class GenerationConfig(Frozen):
    provider: GenerationProvider = "mock"
    model: str | None = Field(None, max_length=200, description="None uses LLM_MODEL from settings")
    temperature: float = Field(0.0, ge=0, le=2)
    max_tokens: int = Field(512, ge=16, le=4096)


class PipelineConfig(Frozen):
    embedding_model: EmbeddingModel = "BAAI/bge-small-en-v1.5"
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    generation: GenerationConfig = GenerationConfig()

    def config_hash(self) -> str:
        return _digest(self.model_dump(mode="json"))

    def index_hash(self) -> str:
        """Pipelines with the same value can share one vector collection."""
        return _digest({"m": self.embedding_model, "c": self.chunking.model_dump(mode="json")})


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


# --- Corpus and ground truth ---


class Document(Frozen):
    id: str
    title: str
    text: str


class Chunk(Frozen):
    """`text == document.text[start:end]` always holds."""

    document_id: str
    index: int
    text: str
    start: int
    end: int


class GoldSpan(Frozen):
    """Evidence for a question. Without offsets the whole document counts as evidence."""

    document_id: str
    start: int | None = Field(None, ge=0)
    end: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _offsets_come_together(self) -> Self:
        if (self.start is None) != (self.end is None):
            raise ValueError("start and end must be given together")
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


class Question(Frozen):
    id: str
    text: str
    reference_answer: str | None = None
    gold: list[GoldSpan] = []


def question_set_hash(questions: list[Question]) -> str:
    """Same questions give the same value, in any order."""
    return _digest(sorted((q.model_dump(mode="json") for q in questions), key=lambda q: q["id"]))


# --- Pipeline output ---


class RetrievedChunk(Frozen):
    rank: int = Field(ge=1)
    score: float
    chunk: Chunk


class StageTimings(Frozen):
    embed_ms: float = 0
    search_ms: float = 0
    rerank_ms: float = 0
    generate_ms: float = 0

    @property
    def total_ms(self) -> float:
        return self.embed_ms + self.search_ms + self.rerank_ms + self.generate_ms


# What the mock answers when no sentence fits. It claims nothing, so it cannot be unsupported.
NOTHING_FOUND = "No relevant information was found in the retrieved documents."


class Answer(Frozen):
    text: str
    citations: list[int] = Field([], description="Ranks of the retrieved chunks the answer cites")
    provider: GenerationProvider
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class PipelineOutput(Frozen):
    retrieved: list[RetrievedChunk]
    answer: Answer
    timings: StageTimings


# --- Scores ---


class MetricScore(Frozen):
    """`value` is None when the metric could not be computed; `detail` then says why."""

    name: str
    value: FiniteFloat | None
    provider: ScoreProvider
    detail: str | None = None


class QuestionResult(Frozen):
    question_id: str
    output: PipelineOutput | None = None
    scores: list[MetricScore] = []
    cost_usd: float = 0
    error: str | None = None


class AggregateMetric(Frozen):
    mean: FiniteFloat | None
    n: int = Field(description="Questions that produced a value")
    provider: ScoreProvider


class LatencySummary(Frozen):
    p50_ms: float
    p95_ms: float
    stage_mean_ms: dict[str, float]


class ExperimentSummary(Frozen):
    question_count: int
    failed_count: int
    metrics: dict[str, AggregateMetric]
    latency: LatencySummary | None
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int


# --- Diagnostics ---


class Evidence(Frozen):
    metric: str
    value: float
    threshold: float | None = None
    question_ids: list[str] = []


class Finding(Frozen):
    code: str
    severity: Severity
    title: str
    explanation: str
    recommendation: str
    evidence: list[Evidence] = Field(min_length=1)
    suggested_config: PipelineConfig | None = None


class AgentDiagnosis(Frozen):
    """`available` is False without an LLM key. Text is never invented in that case."""

    available: bool
    summary: str | None = None
    recommendations: list[str] = []
    cited_metrics: dict[str, float] = {}
    rejected_claims: list[str] = Field([], description="Cited values that did not match the database")
    reason: str | None = None


class DiagnosticReport(Frozen):
    experiment_id: UUID
    findings: list[Finding]
    agent: AgentDiagnosis | None = None


# --- REST payloads ---


class DatasetCreate(Frozen):
    name: Name
    description: str = Field("", max_length=2000)


class DatasetOut(Frozen):
    id: UUID
    name: str
    description: str
    version: int = Field(description="Goes up whenever the documents change")
    document_count: int
    question_count: int
    created_at: datetime


class DocumentOut(Frozen):
    id: UUID
    title: str
    char_count: int
    created_at: datetime


class DocumentText(DocumentOut):
    text: str


class GoldEvidenceIn(Frozen):
    """`document` is a title in the dataset. `quote` must occur in it exactly once."""

    document: Name
    quote: str | None = Field(None, min_length=1, max_length=10_000)


class QuestionIn(Frozen):
    text: QuestionText
    reference_answer: str | None = Field(None, max_length=10_000)
    evidence: list[GoldEvidenceIn] = Field([], max_length=50)


class QuestionsImport(Frozen):
    questions: list[QuestionIn] = Field(min_length=1, max_length=5000)


class PipelineCreate(Frozen):
    name: Name
    config: PipelineConfig


class PipelineOut(Frozen):
    id: UUID
    name: str
    config: PipelineConfig
    config_hash: str
    created_at: datetime


class ExperimentCreate(Frozen):
    name: Name
    dataset_id: UUID
    pipeline_id: UUID


class ExperimentOut(Frozen):
    id: UUID
    name: str
    dataset_id: UUID
    dataset_name: str
    dataset_version: int
    question_set_hash: str
    pipeline_id: UUID | None
    pipeline_name: str
    config: PipelineConfig
    config_hash: str
    status: ExperimentStatus
    progress_done: int
    progress_total: int
    error: str | None
    summary: ExperimentSummary | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class ResultOut(Frozen):
    question: Question
    result: QuestionResult


class CompareRequest(Frozen):
    experiment_ids: list[UUID] = Field(min_length=2, max_length=10)

    @model_validator(mode="after")
    def _ids_are_distinct(self) -> Self:
        if len(set(self.experiment_ids)) != len(self.experiment_ids):
            raise ValueError("experiment_ids must be distinct")
        return self


class MetricComparison(Frozen):
    metric: str
    lower_is_better: bool
    values: dict[UUID, float | None]
    providers: dict[UUID, ScoreProvider | None]
    best: list[UUID] = Field([], description="Every tied winner; empty when not comparable")
    comparable: bool
    reason: str | None = None


class ComparisonOut(Frozen):
    experiments: list[ExperimentOut]
    metrics: list[MetricComparison]


class PlaygroundRequest(Frozen):
    dataset_id: UUID
    config: PipelineConfig
    question: QuestionText


class ComponentHealth(Frozen):
    ok: bool
    detail: str | None = None


class ErrorDetail(Frozen):
    field: str
    message: str


class ErrorOut(Frozen):
    code: str
    message: str
    details: list[ErrorDetail] = []


class HealthOut(Frozen):
    status: Literal["ok", "degraded"]
    components: dict[str, ComponentHealth]
    llm_configured: bool
    judge: Literal["heuristic", "live"]
