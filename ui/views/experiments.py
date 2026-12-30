from collections import Counter
from uuid import UUID

import streamlit as st

from rageval.contracts import (
    GENERATION_METRICS,
    LOWER_IS_BETTER,
    RETRIEVAL_METRICS,
    ExperimentCreate,
    ExperimentOut,
    ResultOut,
)
from ui import client
from ui.client import ApiError
from ui.common import (
    ACTIVE,
    METRICS,
    NA,
    PROVIDERS,
    config_table,
    delete_control,
    esc,
    experiment_label,
    finish,
    format_value,
    guard,
    load,
    metric_label,
    page,
    prices_missing,
    show_error,
    show_output,
    stage_chart,
    summary_value,
    table,
    when,
)

WORST, ALL, FAILED = "Worst 10", "All questions", "Failed"

page("Experiments", "Run every question of a dataset through a pipeline and score the results.")
experiments = load(client.list_experiments)


@st.fragment(run_every=2)
def live_progress(known: set[UUID]) -> None:
    with guard():
        active = [e for e in client.list_experiments() if e.status in ACTIVE]
        if {e.id for e in active} != known:
            st.rerun()
        # Oldest first is the order in which they run.
        for e in reversed(active):
            if e.status == "queued":
                text = f"{esc(e.name)}: queued. Experiments run one at a time."
            else:
                text = f"{esc(e.name)}: running, {e.progress_done} of {e.progress_total} questions done"
            st.progress(e.progress_done / max(e.progress_total, 1), text)


# A finished experiment never changes, so its rows are fetched once.
@st.cache_data(max_entries=8, show_spinner="Loading results…")
def finished_results(experiment_id: UUID, total: int) -> list[ResultOut]:
    return client.list_results(experiment_id, total)


def start_form() -> None:
    datasets, pipelines = load(client.list_datasets), load(client.list_pipelines)
    if not datasets or not pipelines:
        st.info("An experiment needs a dataset with questions, and a pipeline.", icon=":material/info:")
        if not datasets:
            st.page_link("views/datasets.py", label="Add a dataset", icon=":material/folder_open:")
        if not pipelines:
            st.page_link("views/pipelines.py", label="Create a pipeline", icon=":material/tune:")
        return
    with st.expander("Start an experiment", expanded=not experiments, icon=":material/play_arrow:"):
        with st.form("start", border=False):
            name = st.text_input("Name", max_chars=200, placeholder="For example: hybrid search, top 5")
            left, right = st.columns(2)
            dataset = left.selectbox(
                "Dataset", datasets, format_func=lambda d: f"{d.name} ({d.question_count} questions)"
            )
            pipeline = right.selectbox("Pipeline", pipelines, format_func=lambda p: p.name)
            if st.form_submit_button("Start", type="primary"):
                with guard():
                    body = ExperimentCreate(name=name, dataset_id=dataset.id, pipeline_id=pipeline.id)
                    started = client.create_experiment(body)
                    st.session_state["experiment"] = started.id
                    finish(f"Queued {started.name}.")


def show_summary(experiment: ExperimentOut, results: list[ResultOut]) -> None:
    summary = experiment.summary
    reasons = {
        name: Counter(
            s.detail
            for r in results
            for s in r.result.scores
            if s.name == name and s.value is None and s.detail
        )
        for name in METRICS
    }
    for title, names in (("Retrieval", RETRIEVAL_METRICS), ("Answer quality", GENERATION_METRICS)):
        st.markdown(f"**{title}**")
        for column, name in zip(st.columns(5), names, strict=False):
            value, note = summary_value(experiment, name)
            with column:
                st.metric(metric_label(name), format_value(name, value), help=METRICS[name][1])
                st.caption(note if value is not None else f"No value: {note}")
                metric = summary.metrics.get(name)
                missing = summary.question_count - (metric.n if metric else 0)
                if missing:
                    why = reasons[name].most_common(1)
                    text = f"Scored {summary.question_count - missing} of {summary.question_count}"
                    st.caption(text + (f". Most often: {esc(why[0][0])}" if why else ""))
                if name in LOWER_IS_BETTER:
                    st.caption("Lower is better")

    st.markdown("**Speed and cost**")
    speed = st.columns(5)
    for column, name in zip(speed, ("latency_p50_ms", "latency_p95_ms", "cost_usd"), strict=False):
        value, note = summary_value(experiment, name)
        column.metric(metric_label(name), format_value(name, value), help=METRICS[name][1])
        if value is None:
            column.caption(f"No value: {note}")
        elif name == "cost_usd" and experiment.config.generation.provider == "mock":
            column.caption("The mock generator is free")
    speed[3].metric("Tokens", f"{summary.prompt_tokens + summary.completion_tokens:,}")
    speed[4].metric("Failed questions", f"{summary.failed_count} of {summary.question_count}")
    if summary.latency:
        st.markdown("**Average time per stage**")
        stage_chart(summary.latency.stage_mean_ms, key="summary-stages")


def gold_text(dataset_id: UUID, document_id: str, titles: dict[str, str]) -> str | None:
    """The document's text, or None after saying why it cannot be shown."""
    try:
        if document_id in titles:
            return client.get_document(dataset_id, document_id).text
    except ApiError as exc:
        if exc.error.code != "not_found":
            show_error(exc.error)
            return None
    st.caption("This document has since been deleted, so its text cannot be shown.")
    return None


def show_gold(row: ResultOut, dataset_id: UUID, titles: dict[str, str]) -> None:
    st.markdown("**Gold evidence**")
    if not row.question.gold:
        st.caption("None given, so retrieval cannot be scored for this question.")
    retrieved = row.result.output.retrieved if row.result.output else []
    for number, gold in enumerate(row.question.gold, 1):
        title = esc(titles.get(gold.document_id, "a deleted document"))
        same = [item for item in retrieved if item.chunk.document_id == gold.document_id]
        if gold.start is None or gold.end is None:
            found = f"retrieved at rank {same[0].rank}" if same else "not retrieved"
            st.markdown(f"{number}. {title}, whole document: **{found}**")
            if text := gold_text(dataset_id, gold.document_id, titles):
                with st.expander("Document text"):
                    st.text(text)
            continue
        covered, rank = max(
            ((min(i.chunk.end, gold.end) - max(i.chunk.start, gold.start), -i.rank) for i in same),
            default=(0, 0),
        )
        share = covered / (gold.end - gold.start)
        found = (
            f"{share:.0%} inside the chunk at rank {-rank}" if covered > 0 else "not in the retrieved chunks"
        )
        st.markdown(f"{number}. {title}, characters {gold.start:,} to {gold.end:,}: **{found}**")
        if text := gold_text(dataset_id, gold.document_id, titles):
            st.text(text[gold.start : gold.end])


def show_question(row: ResultOut, experiment: ExperimentOut, titles: dict[str, str]) -> None:
    result = row.result
    st.markdown("**Question**")
    st.text(row.question.text)
    if result.error:
        st.error("This question failed, so it has no answer and no scores.", icon=":material/error:")
        st.text(result.error)
    st.markdown("**Reference answer**")
    st.text(row.question.reference_answer or "None given, so answer correctness cannot be scored.")
    show_gold(row, experiment.dataset_id, titles)
    if result.output:
        show_output(result.output, titles, f"question-{row.question.id}")
        if result.cost_usd or not prices_missing(experiment):
            st.caption(f"Cost: {format_value('cost_usd', result.cost_usd)}")
        else:
            st.caption(f"Cost: {NA}, LLM prices are not set")
    if result.scores:
        st.markdown("**Scores**")
        table(
            [
                {
                    "Metric": metric_label(s.name),
                    "Value": format_value(s.name, s.value),
                    "Scored by": PROVIDERS[s.provider],
                    "Note": s.detail or ("" if s.value is not None else "No reason was given"),
                }
                for s in result.scores
            ],
            height="content",
        )


def show_results(experiment: ExperimentOut, results: list[ResultOut]) -> None:
    st.subheader("Results per question")
    left, right = st.columns(2)
    scope = left.radio("Show", [ALL, WORST, FAILED], horizontal=True, key=f"scope-{experiment.id}")
    numbered = list(enumerate(results, 1))
    names = [*RETRIEVAL_METRICS, *GENERATION_METRICS]
    scores = {r.question.id: {s.name: s for s in r.result.scores} for r in results}
    key = f"question-{experiment.id}-{scope}"
    if scope == FAILED:
        numbered = [(n, r) for n, r in numbered if r.result.error]
        if not numbered:
            st.success("No question failed.", icon=":material/check_circle:")
            return
    elif scope == WORST:
        name = right.selectbox("Rank by", names, format_func=metric_label)
        key += name
        scored = [
            (n, r)
            for n, r in numbered
            if (s := scores[r.question.id].get(name)) is not None and s.value is not None
        ]
        if len(scored) < len(results):
            missing = len(results) - len(scored)
            st.caption(f"{missing} question(s) without a value for {metric_label(name)} are left out.")
        if not scored:
            return
        numbered = sorted(
            scored, key=lambda nr: scores[nr[1].question.id][name].value, reverse=name in LOWER_IS_BETTER
        )[:10]

    providers = {s.name: s.provider for r in results for s in r.result.scores}
    rows = []
    for number, row in numbered:
        cells = {
            f"{metric_label(name)} ({providers[name]})": format_value(name, s.value)
            if (s := scores[row.question.id].get(name))
            else NA
            for name in names
            if name in providers
        }
        status = "✗ Failed" if row.result.error else "✓ Scored"
        rows.append({"#": number, "Question": row.question.text, "Status": status} | cells)
    table(rows, column_config={"Question": st.column_config.TextColumn(width="large")})
    st.caption("The words in brackets say how a score was made. Open a question to see why a value is n/a.")

    by_id = {row.question.id: (number, row) for number, row in numbered}
    chosen = st.selectbox(
        "Open a question",
        list(by_id),
        format_func=lambda i: f"{by_id[i][0]}. {by_id[i][1].question.text}",
        key=key,
    )
    with st.container(border=True):
        titles = {str(d.id): d.title for d in load(client.list_documents, experiment.dataset_id)}
        show_question(by_id[chosen][1], experiment, titles)


start_form()
if active_ids := {e.id for e in experiments if e.status in ACTIVE}:
    st.subheader("In progress")
    live_progress(active_ids)
if not experiments:
    st.info("There are no experiments yet.", icon=":material/info:")
    st.stop()

by_id = {e.id: e for e in experiments}
experiment = by_id[
    st.selectbox(
        "Open an experiment", list(by_id), format_func=lambda i: experiment_label(by_id[i]), key="experiment"
    )
]
STATUS = {
    "queued": ("schedule", "gray"),
    "running": ("progress_activity", "blue"),
    "completed": ("check_circle", "green"),
    "failed": ("error", "red"),
}
icon, color = STATUS[experiment.status]
st.badge(experiment.status.capitalize(), icon=f":material/{icon}:", color=color)
st.caption(
    f"{esc(experiment.dataset_name)}, version {experiment.dataset_version} · pipeline "
    f"{esc(experiment.pipeline_name)} · started {when(experiment.started_at)} · finished "
    f"{when(experiment.finished_at)}"
)
with st.expander("Settings of this run"):
    config_table(experiment.config)
if experiment.error:
    st.error("The experiment failed.", icon=":material/error:")
    st.text(experiment.error)

if experiment.status in ACTIVE:
    st.info("Scores appear here when the experiment is complete.", icon=":material/info:")
else:
    results = load(finished_results, experiment.id, experiment.progress_done)
    if experiment.summary:
        show_summary(experiment, results)
    if results:
        show_results(experiment, results)
    delete_control(
        "Delete experiment",
        f"This deletes **{esc(experiment.name)}** and its {experiment.progress_done} question results. "
        "The dataset and the pipeline stay. This cannot be undone.",
        lambda: client.delete_experiment(experiment.id),
        f"Deleted {experiment.name}.",
        "delete-experiment",
        experiment.id,
    )
