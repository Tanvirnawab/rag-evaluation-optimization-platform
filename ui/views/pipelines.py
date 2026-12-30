import streamlit as st

from rageval.contracts import PipelineConfig, PipelineCreate, PlaygroundRequest
from ui import client
from ui.common import (
    GENERATORS,
    config_inputs,
    config_table,
    delete_control,
    esc,
    finish,
    guard,
    load,
    page,
    show_output,
    table,
    when,
)

page("Pipelines", "How documents are split, searched and answered from.")
pipelines = load(client.list_pipelines)
saved_tab, new_tab, playground_tab = st.tabs(["Saved pipelines", "New pipeline", "Playground"])

with new_tab, st.form("new-pipeline"):
    name = st.text_input("Name", max_chars=200)
    config = config_inputs(PipelineConfig(), "new")
    if st.form_submit_button("Create pipeline", type="primary"):
        with guard():
            body = PipelineCreate(name=name, config=PipelineConfig.model_validate(config))
            finish(f"Created {client.create_pipeline(body).name}.")

with saved_tab:
    if not pipelines:
        st.info("There are no pipelines yet. Create one in the next tab.", icon=":material/info:")
    else:
        table(
            [
                {
                    "Name": p.name,
                    "Chunking": f"{p.config.chunking.strategy}, {p.config.chunking.chunk_size} characters",
                    "Search": p.config.retrieval.mode + (" + rerank" if p.config.retrieval.rerank else ""),
                    "Top k": p.config.retrieval.top_k,
                    "Generator": GENERATORS[p.config.generation.provider],
                    "Embedding model": p.config.embedding_model,
                    "Created": when(p.created_at),
                }
                for p in pipelines
            ]
        )
        pipeline = st.selectbox("Open a pipeline", pipelines, format_func=lambda p: p.name, key="pipeline")
        # The hash in the key loads the stored values again after an edit.
        key = f"edit-{pipeline.id}-{pipeline.config_hash}"
        with st.form(key):
            st.markdown("**Edit**")
            new_name = st.text_input("Name", pipeline.name, 200, key=f"{key}-name")
            config = config_inputs(pipeline.config, key)
            st.caption("Experiments keep the settings they ran with, so an edit never changes past results.")
            if st.form_submit_button("Save changes"):
                with guard():
                    body = PipelineCreate(name=new_name, config=PipelineConfig.model_validate(config))
                    finish(f"Saved {client.update_pipeline(pipeline.id, body).name}.")
        delete_control(
            "Delete pipeline",
            f"This deletes **{esc(pipeline.name)}**. Its experiments and their results stay.",
            lambda: client.delete_pipeline(pipeline.id),
            f"Deleted {pipeline.name}.",
            "delete-pipeline",
            pipeline.id,
        )

with playground_tab:
    datasets = [d for d in load(client.list_datasets) if d.document_count]
    if not datasets:
        st.info("The playground needs a dataset with documents.", icon=":material/info:")
        st.page_link("views/datasets.py", label="Go to Datasets", icon=":material/folder_open:")
        st.stop()
    st.caption("Ask one question without starting an experiment. Nothing is stored and nothing is scored.")
    with st.form("playground"):
        left, right = st.columns(2)
        dataset = left.selectbox("Dataset", datasets, format_func=lambda d: d.name)
        configs = {"Default settings": PipelineConfig()} | {f"{p.name} (saved)": p.config for p in pipelines}
        choice = right.selectbox("Pipeline", list(configs), index=1 if pipelines else 0)
        question = st.text_area("Question", max_chars=4000, height=80)
        if st.form_submit_button("Ask", type="primary"):
            st.session_state.pop("answer", None)
            with guard():
                request = PlaygroundRequest(dataset_id=dataset.id, config=configs[choice], question=question)
                with st.spinner(
                    "Asking… The first question after a change builds the index, which can take minutes."
                ):
                    output = client.ask(request)
                    titles = {str(d.id): d.title for d in client.list_documents(dataset.id)}
                st.session_state["answer"] = (request, output, titles)
    if "answer" in st.session_state:
        request, output, titles = st.session_state["answer"]
        st.markdown("**Question**")
        st.text(request.question)
        show_output(output, titles, "playground")
        with st.expander("Settings used"):
            config_table(request.config)
