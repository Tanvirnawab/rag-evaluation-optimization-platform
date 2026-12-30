import streamlit as st

from ui import client
from ui.common import esc, finish, format_value, guard, load, metric_label, page, summary_value, table, when

KEY_METRICS = ("recall_at_k", "ndcg_at_k", "faithfulness", "hallucination", "latency_p50_ms")
COMPONENTS = {"postgres": "PostgreSQL", "qdrant": "Qdrant"}

page("Overview", "Measure, compare and improve retrieval-augmented generation pipelines.")
health = load(client.health)


def card(title: str, state: str, icon: str, color: str, note: str) -> None:
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        st.badge(state, icon=f":material/{icon}:", color=color)
        st.caption(note)


columns = st.columns(len(health.components) + 2)
for column, (name, component) in zip(columns, health.components.items(), strict=False):
    with column:
        title = COMPONENTS.get(name, esc(name))
        if component.ok:
            card(title, "Running", "check_circle", "green", "Reachable from the API.")
        else:
            reason = esc(component.detail or "no detail given")
            card(title, "Not reachable", "error", "red", f"Reason: {reason}. Check `docker compose ps`.")
with columns[-2]:
    if health.llm_configured:
        card("LLM", "Configured", "check_circle", "green", "Pipelines can generate answers with an LLM.")
    else:
        note = "Only the mock generator can run. Set `LLM_API_KEY` for the API to use an LLM."
        card("LLM", "Not configured", "info", "gray", note)
with columns[-1]:
    if health.judge == "live":
        card(
            "Judge", "Live", "check_circle", "green", "An LLM judges answers. Each score names its provider."
        )
    else:
        note = "Answers are scored by word overlap and embeddings. These are not LLM judgements."
        card("Judge", "Heuristic", "info", "gray", note)

datasets = load(client.list_datasets)
pipelines = load(client.list_pipelines)
experiments = load(client.list_experiments)

if not datasets:
    with st.container(border=True):
        st.subheader("Start here")
        st.markdown(
            "Load the sample dataset: 12 short company documents and 40 questions with known evidence."
        )
        if st.button("Load the sample dataset", type="primary", icon=":material/download:"):
            with guard():
                finish(f"{client.load_sample().name} is ready. Next, create a pipeline.")
        st.page_link("views/datasets.py", label="Or create your own dataset")
elif not pipelines:
    with st.container(border=True):
        st.subheader("Next step: create a pipeline")
        st.markdown("A pipeline says how documents are split, searched and answered from.")
        st.page_link("views/pipelines.py", label="Create a pipeline", icon=":material/tune:")
elif not experiments:
    with st.container(border=True):
        st.subheader("Next step: run an experiment")
        st.markdown(
            "An experiment runs every question of a dataset through a pipeline and scores the result."
        )
        st.page_link("views/experiments.py", label="Start an experiment", icon=":material/science:")

counts = {
    "Datasets": len(datasets),
    "Documents": sum(d.document_count for d in datasets),
    "Questions": sum(d.question_count for d in datasets),
    "Pipelines": len(pipelines),
    "Experiments": len(experiments),
}
for column, (label, count) in zip(st.columns(len(counts)), counts.items(), strict=True):
    column.metric(label, f"{count:,}")

if experiments:
    st.subheader("Latest experiments")
    rows = []
    for experiment in experiments[:10]:
        row = {
            "Experiment": experiment.name,
            "Status": experiment.status.capitalize(),
            "Dataset": experiment.dataset_name,
            "Pipeline": experiment.pipeline_name,
        }
        for name in KEY_METRICS:
            value, note = summary_value(experiment, name)
            row[metric_label(name)] = f"{format_value(name, value)} ({note.split(',')[0].lower()})"
        rows.append(row | {"Created": when(experiment.created_at)})
    table(rows)
    st.caption("The words in brackets say how a score was made, or why it is missing.")
