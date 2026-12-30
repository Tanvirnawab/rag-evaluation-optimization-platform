import streamlit as st

from rageval.contracts import CompareRequest, ComparisonOut, MetricComparison
from ui import client
from ui.common import (
    METRICS,
    PROVIDERS,
    bars,
    experiment_label,
    flat_config,
    format_value,
    load,
    metric_label,
    page,
    prices_missing,
    table,
)

FORMATS = {"md": "Markdown", "json": "JSON", "csv": "CSV"}
MIME = {"md": "text/markdown", "json": "application/json", "csv": "text/csv"}

page("Compare", "Put completed experiments side by side.")
completed = {e.id: e for e in load(client.list_experiments) if e.status == "completed"}
if len(completed) < 2:
    st.info(f"Comparing needs 2 completed experiments. There are {len(completed)}.", icon=":material/info:")
    st.page_link("views/experiments.py", label="Go to Experiments", icon=":material/science:")
    st.stop()

chosen = st.multiselect(
    "Experiments (2 to 10)",
    list(completed),
    default=list(completed)[:2],
    format_func=lambda i: experiment_label(completed[i]),
    max_selections=10,
)
if len(chosen) < 2:
    st.info("Choose at least 2 experiments.", icon=":material/info:")
    st.stop()

request = CompareRequest(experiment_ids=chosen)
comparison: ComparisonOut = load(client.compare, request)
# Names can be long and can repeat, so tables and charts use a letter.
letters = {e.id: chr(ord("A") + i) for i, e in enumerate(comparison.experiments)}
unpriced = {e.id for e in comparison.experiments if prices_missing(e)}

table(
    [
        {
            "": letters[e.id],
            "Experiment": e.name,
            "Dataset": f"{e.dataset_name}, version {e.dataset_version}",
            "Pipeline": e.pipeline_name,
            "Failed questions": f"{e.summary.failed_count} of {e.summary.question_count}"
            if e.summary
            else "n/a",
            "ID": str(e.id)[:8],
        }
        for e in comparison.experiments
    ],
    height="content",
)


def cell(row: MetricComparison, experiment_id) -> str:
    value = row.values.get(experiment_id)
    if row.metric == "cost_usd" and experiment_id in unpriced:
        value = None
    return ("★ " if experiment_id in row.best else "") + format_value(row.metric, value)


def provider_text(row: MetricComparison) -> str:
    names = {i: PROVIDERS[p] if (p := row.providers.get(i)) else "n/a" for i in letters}
    if len(set(names.values())) == 1:
        return next(iter(names.values()))
    return "; ".join(f"{letters[i]}: {name}" for i, name in names.items())


def note_text(row: MetricComparison) -> str:
    if row.comparable:
        return row.reason or ""
    return f"Not comparable: {row.reason or 'no reason was given'}"


st.subheader("Metrics")
table(
    [
        {"Metric": metric_label(row.metric), "Better": "lower" if row.lower_is_better else "higher"}
        | {letters[i]: cell(row, i) for i in letters}
        | {"Scored by": provider_text(row), "Note": note_text(row)}
        for row in comparison.metrics
    ],
    height="content",
)
st.caption("★ marks the best value. Ties have several. A row that is not comparable has no winner.")

st.subheader("Charts")
for start in range(0, len(comparison.metrics), 3):
    for column, row in zip(st.columns(3), comparison.metrics[start : start + 3], strict=False):
        with column, st.container(border=True, height="stretch"):
            st.markdown(f"**{metric_label(row.metric)}**")
            direction = "Lower is better" if row.lower_is_better else "Higher is better"
            st.caption(f"{direction} · {provider_text(row)}")
            if not row.comparable:
                st.text(note_text(row))
                continue
            values = {letters[i]: row.values[i] or 0 for i in letters}
            texts = [cell(row, i) for i in letters]
            is_score = row.metric in METRICS and not row.metric.endswith(("_ms", "_usd"))
            bars(
                list(values),
                list(values.values()),
                texts,
                alt=f"{metric_label(row.metric)}: "
                + ", ".join(map(" ".join, zip(values, texts, strict=True))),
                key=f"chart-{row.metric}",
                top=1 if is_score else max(values.values()),
            )
            if row.reason:
                st.text(row.reason)

st.subheader("Configuration differences")
settings = {
    e.id: {
        "dataset": e.dataset_name,
        "dataset version": str(e.dataset_version),
        "question set": e.question_set_hash,
    }
    | flat_config(e.config)
    for e in comparison.experiments
}
names = next(iter(settings.values()))
different = [name for name in names if len({s[name] for s in settings.values()}) > 1]
if different:
    table(
        [{"Setting": name} | {letters[i]: settings[i][name] for i in letters} for name in different],
        height="content",
    )
else:
    st.caption("These experiments used the same dataset, questions and settings.")

st.subheader("Report")
file_format = st.radio("Format", list(FORMATS), horizontal=True, format_func=FORMATS.get)
st.download_button(
    "Download report",
    load(client.compare_report, request, file_format),
    f"rageval-comparison.{file_format}",
    MIME[file_format],
    icon=":material/download:",
    on_click="ignore",
)
