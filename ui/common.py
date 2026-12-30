"""Shared pieces of the pages: safe text, errors, metric wording, charts and the config form."""

import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, TypeVar, get_args
from uuid import UUID

import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, ValidationError

from rageval.contracts import (
    ChunkingConfig,
    EmbeddingModel,
    ErrorDetail,
    ErrorOut,
    ExperimentOut,
    GenerationProvider,
    PipelineConfig,
    PipelineOutput,
    RerankerModel,
    RetrievalConfig,
)
from ui.client import ApiError, api_url

T = TypeVar("T")

NA = "n/a"
ACTIVE = ("queued", "running")

METRICS = {
    "recall_at_k": ("Recall@k", "Share of the gold evidence that was retrieved."),
    "precision_at_k": ("Precision@k", "Share of the retrieved chunks that hold gold evidence."),
    "mrr": ("MRR", "1 divided by the rank of the first useful chunk."),
    "ndcg_at_k": ("NDCG@k", "Rewards useful chunks near the top of the ranking."),
    "faithfulness": ("Faithfulness", "How far the answer is supported by the retrieved text."),
    "answer_relevancy": ("Answer relevancy", "How well the answer addresses the question."),
    "answer_correctness": ("Answer correctness", "Agreement with the reference answer."),
    "citation_accuracy": ("Citation accuracy", "Share of citations that point to gold evidence."),
    "hallucination": ("Hallucination", "Unsupported content in the answer. Lower is better."),
    "latency_p50_ms": ("Latency p50", "Half of the questions were faster than this."),
    "latency_p95_ms": ("Latency p95", "95% of the questions were faster than this."),
    "cost_usd": ("Cost", "Answer generation only. Judge calls are not included."),
}
PROVIDERS = {
    "exact": "Exact",
    "heuristic": "Heuristic, not LLM-judged",
    "ragas": "RAGAS, LLM-judged",
    "deepeval": "DeepEval, LLM-judged",
}
GENERATORS = {"mock": "Mock (extracts text, no LLM)", "openai": "OpenAI-compatible LLM"}
# Passes the contrast and lightness checks on the light and the dark background of .streamlit/config.toml.
BAR_COLOR = "#338ced"
STAGES = {"embed_ms": "Embed", "search_ms": "Search", "rerank_ms": "Rerank", "generate_ms": "Generate"}


# --- Text ---


def esc(text: object) -> str:
    """Untrusted text for places that only accept Markdown. Long text belongs in `st.text`."""
    escaped = re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", " ".join(str(text).split()))
    # Streamlit turns emoji codes and bare links into live elements even when they are escaped.
    return re.sub(r"(\\[:@]|www\\\.)", "\\1\u200b", escaped)


def when(moment: datetime | None) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC") if moment else "not yet"


def experiment_label(experiment: ExperimentOut) -> str:
    # Names can repeat, and Streamlit tells options apart by their label.
    return f"{experiment.name} · {when(experiment.created_at)} · #{str(experiment.id)[:8]}"


# --- Page flow and errors ---


def page(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)
    if message := st.session_state.pop("flash", None):
        st.success(esc(message), icon=":material/check_circle:")


def finish(message: str) -> None:
    """Reload the page after a change and say what happened."""
    st.session_state["flash"] = message
    st.rerun()


def _field_label(field: str) -> str:
    parts = field.removeprefix("body.").split(".")
    return " › ".join(f"item {int(p) + 1}" if p.isdecimal() else p.replace("_", " ") for p in parts)


def show_error(error: ErrorOut) -> None:
    lines = [f"**{esc(error.message)}**", ""]
    lines += [f"- {esc(_field_label(d.field))}: {esc(d.message)}" for d in error.details[:20]]
    if len(error.details) > 20:
        lines.append(f"- and {len(error.details) - 20} more")
    if error.code == "unreachable":
        lines.append(
            "Start the platform with `docker compose up -d`, wait a few seconds and reload this page. "
            f"If the API runs elsewhere, set `API_URL` (now `{api_url()}`) and restart the dashboard."
        )
    elif error.code == "unauthorized":
        lines.append("Set `API_KEY` for the dashboard to the same value as for the API and restart it.")
    elif error.code == "llm_not_configured":
        lines.append("Set `LLM_API_KEY` for the API, or use a pipeline with the mock generator.")
    elif error.code == "dependency_unavailable":
        lines.append("Check that PostgreSQL and Qdrant are running: `docker compose ps`.")
    st.error("\n".join(lines), icon=":material/error:")


@contextmanager
def guard() -> Iterator[None]:
    """Show API errors and invalid form input instead of a stack trace."""
    try:
        yield
    except ApiError as exc:
        show_error(exc.error)
    except ValidationError as exc:
        details = [
            ErrorDetail(
                field=".".join(map(str, e["loc"])) or "input", message=e["msg"].removeprefix("Value error, ")
            )
            for e in exc.errors(include_url=False, include_input=False)
        ]
        message = "Nothing was sent. Please correct the input."
        show_error(ErrorOut(code="validation_error", message=message, details=details))


def load(fetch: Callable[..., T], *args: Any) -> T:
    """Data the rest of the page cannot do without."""
    try:
        return fetch(*args)
    except ApiError as exc:
        show_error(exc.error)
        st.stop()


def delete_control(
    label: str, consequence: str, delete: Callable[[], None], done: str, key: str, target: UUID | str
) -> None:
    """`consequence` is Markdown, so escape names in it.

    `target` is the ID of what gets deleted. It is part of the button's identity: if the object is gone and
    the selection has moved on, a click on the old button must not delete the new selection.
    """
    key = f"{key}-{target}"
    with st.popover(label, icon=":material/delete:", key=f"{key}-popover"):
        st.warning(consequence, icon=":material/warning:")
        if st.button("Delete permanently", type="primary", key=key):
            with guard():
                delete()
                finish(done)


# --- Metrics ---


def metric_label(name: str) -> str:
    return METRICS[name][0] if name in METRICS else name


def format_value(name: str, value: float | None) -> str:
    if value is None:
        return NA
    if name.endswith("_ms"):
        return f"{value:,.0f} ms" if value >= 10 else f"{value:.1f} ms"
    if name == "cost_usd":
        return f"${value:,.4f}"
    return f"{value:.3f}" if name in METRICS else f"{value:g}"


def prices_missing(experiment: ExperimentOut) -> bool:
    """The API reports paid tokens as free until prices are set. Do not show that as a cost of 0."""
    s = experiment.summary
    paid = experiment.config.generation.provider == "openai"
    return bool(paid and s and s.cost_usd == 0 and s.prompt_tokens + s.completion_tokens > 0)


def summary_value(experiment: ExperimentOut, name: str) -> tuple[float | None, str]:
    """The value and a note: its provider, or why there is no value."""
    summary = experiment.summary
    if summary is None:
        return None, "run failed" if experiment.status == "failed" else f"still {experiment.status}"
    if name == "cost_usd":
        return (None, "LLM prices not set") if prices_missing(experiment) else (summary.cost_usd, "Exact")
    if name.startswith("latency_"):
        if summary.latency is None:
            return None, "no question succeeded"
        latency = summary.latency.p50_ms if name == "latency_p50_ms" else summary.latency.p95_ms
        return latency, "Exact"
    metric = summary.metrics.get(name)
    if metric is None:
        return None, "not scored"
    return metric.mean, PROVIDERS[metric.provider] if metric.mean is not None else "no question had a value"


# --- Tables and charts ---


def table(rows: Sequence[dict[str, Any]], **kwargs: Any) -> None:
    """`st.dataframe` draws cells as plain text. `st.table` would render them as Markdown."""
    st.dataframe(list(rows), hide_index=True, **kwargs)


def bars(labels: list[str], values: list[float], texts: list[str], *, alt: str, key: str, top: float) -> None:
    """One series, so one colour and a value on every bar instead of an axis."""
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            text=texts,
            orientation="h",
            width=0.6,
            textposition="outside",
            cliponaxis=False,
            marker={"cornerradius": 4, "color": BAR_COLOR},
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    figure.update_xaxes(visible=False, range=[0, (top or 1) * 1.4], fixedrange=True)
    figure.update_yaxes(
        autorange="reversed", type="category", fixedrange=True, showgrid=False, ticksuffix="  "
    )
    figure.update_layout(height=32 * len(labels) + 8, margin={"l": 0, "r": 0, "t": 4, "b": 4})
    st.plotly_chart(figure, key=key, alt=alt, config={"displayModeBar": False})


def stage_chart(stages: dict[str, float], key: str) -> None:
    values = [stages.get(name, 0) for name in STAGES]
    # Reranking is optional. A bare 0 would look like a measurement.
    texts = [
        "not used" if name == "rerank_ms" and not value else format_value("_ms", value)
        for name, value in zip(STAGES, values, strict=True)
    ]
    alt = "Time per stage: " + ", ".join(f"{s} {t}" for s, t in zip(STAGES.values(), texts, strict=True))
    bars(list(STAGES.values()), values, texts, alt=alt, key=key, top=max(values))


# --- Pipeline configuration ---


def flat_config(config: PipelineConfig) -> dict[str, str]:
    flat = {"embedding_model": config.embedding_model}
    for group in ("chunking", "retrieval", "generation"):
        for field, value in getattr(config, group).model_dump().items():
            flat[f"{group}.{field}"] = str(value)
    if config.generation.model is None:
        paid = config.generation.provider == "openai"
        flat["generation.model"] = "LLM_MODEL of the API" if paid else "none, the mock needs no model"
    return flat


def config_table(config: PipelineConfig) -> None:
    table(
        [{"Setting": name, "Value": value} for name, value in flat_config(config).items()], height="content"
    )


def _number(label: str, model: BaseModel, field: str, key: str, note: str, step: float = 1) -> float:
    schema = type(model).model_json_schema()["properties"][field]
    value = getattr(model, field)
    low, high = (type(value)(schema[bound]) for bound in ("minimum", "maximum"))
    text = f"{note} Allowed: {low:g} to {high:g}."
    return st.number_input(label, low, high, value, type(value)(step), key=f"{key}-{field}", help=text)


def config_inputs(config: PipelineConfig, key: str) -> dict[str, Any]:
    """Inputs for every setting. Validate the result with `PipelineConfig` when the form is sent."""

    def choice(label: str, options: tuple[str, ...], value: str, field: str, note: str, **kwargs: Any) -> str:
        index = options.index(value)
        return st.selectbox(label, options, index, key=f"{key}-{field}", help=note, **kwargs)

    chunking, retrieval, generation = config.chunking, config.retrieval, config.generation
    left, middle, right = st.columns(3)
    with left:
        st.markdown("**Index**")
        note = "Turns text into vectors. Changing it rebuilds the index."
        embedding_model = choice(
            "Embedding model", get_args(EmbeddingModel), config.embedding_model, "embedding_model", note
        )
        strategies = get_args(ChunkingConfig.model_fields["strategy"].annotation)
        note = "Fixed cuts by length, recursive prefers paragraph breaks, sentence keeps sentences whole."
        chunks = {
            "strategy": choice("Chunking strategy", strategies, chunking.strategy, "strategy", note),
            "chunk_size": _number(
                "Chunk size", chunking, "chunk_size", key, "Most characters per chunk.", 50
            ),
            "chunk_overlap": _number(
                "Chunk overlap",
                chunking,
                "chunk_overlap",
                key,
                "Characters shared by neighbours. At most half of the chunk size.",
                10,
            ),
        }
    with middle:
        st.markdown("**Retrieval**")
        modes = get_args(RetrievalConfig.model_fields["mode"].annotation)
        note = "Dense searches by meaning. Hybrid adds keyword search, which helps with codes and names."
        search = {
            "mode": choice("Search mode", modes, retrieval.mode, "mode", note),
            "top_k": _number("Top k", retrieval, "top_k", key, "Chunks given to the generator."),
            "candidate_k": _number(
                "Candidate pool",
                retrieval,
                "candidate_k",
                key,
                "Chunks fetched before fusion and reranking. At least top k.",
            ),
            "rerank": st.checkbox(
                "Rerank candidates",
                retrieval.rerank,
                key=f"{key}-rerank",
                help="A second model reorders the pool. Often better, always slower.",
            ),
            "reranker_model": choice(
                "Reranker model",
                get_args(RerankerModel),
                retrieval.reranker_model,
                "reranker_model",
                "Used only when reranking is on.",
            ),
        }
    with right:
        st.markdown("**Generation**")
        note = "The mock needs no key and costs nothing. The LLM option needs LLM_API_KEY on the API."
        answer = {
            "provider": choice(
                "Generator",
                get_args(GenerationProvider),
                generation.provider,
                "provider",
                note,
                format_func=GENERATORS.get,
            ),
            "model": st.text_input(
                "LLM model",
                generation.model or "",
                200,
                key=f"{key}-model",
                placeholder="LLM_MODEL of the API",
                help="Leave empty to use LLM_MODEL from the API settings. The mock ignores it.",
            ).strip()
            or None,
            "temperature": _number(
                "Temperature", generation, "temperature", key, "0 gives the most repeatable answers.", 0.1
            ),
            "max_tokens": _number("Max tokens", generation, "max_tokens", key, "Longest answer.", 16),
        }
    return {"embedding_model": embedding_model, "chunking": chunks, "retrieval": search, "generation": answer}


# --- Answers ---


def show_output(output: PipelineOutput, titles: dict[str, str], key: str) -> None:
    """The answer, its citations, the retrieved chunks and the timings of one question."""
    answer = output.answer
    st.markdown("**Answer**")
    with st.container(border=True):
        st.text(answer.text or "The answer is empty.")
    tokens = f"{answer.prompt_tokens:,} prompt and {answer.completion_tokens:,} completion tokens"
    st.caption(f"{GENERATORS[answer.provider]} · model {esc(answer.model)} · {tokens}")
    ranks = {item.rank for item in output.retrieved}
    if missing := [str(c) for c in answer.citations if c not in ranks]:
        st.warning(
            f"The answer cites {', '.join(missing)}, which was not retrieved.", icon=":material/warning:"
        )
    elif not answer.citations:
        st.caption("The answer cites no chunk.")

    st.markdown(f"**Retrieved chunks ({len(output.retrieved)})**")
    if not output.retrieved:
        st.caption("Nothing was retrieved.")
    for item in output.retrieved:
        chunk = item.chunk
        cited = item.rank in answer.citations
        title = esc(titles.get(chunk.document_id, "a deleted document"))
        label = f"{item.rank}. {title} · retrieval score {item.score:.3f}" + (" · **cited**" if cited else "")
        with st.expander(label, icon=":material/format_quote:" if cited else ":material/notes:"):
            st.caption(f"Characters {chunk.start:,} to {chunk.end:,}")
            st.text(chunk.text)

    st.markdown(f"**Time per stage** (total {format_value('_ms', output.timings.total_ms)})")
    stage_chart(output.timings.model_dump(), key=f"{key}-stages")
