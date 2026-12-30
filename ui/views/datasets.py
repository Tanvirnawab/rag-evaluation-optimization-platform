import streamlit as st

from rageval.contracts import DatasetCreate, QuestionsImport
from ui import client
from ui.common import delete_control, esc, finish, guard, load, page, table, when

QUESTION_FORMAT = """{
  "questions": [
    {
      "text": "How many days of annual leave do employees get?",
      "reference_answer": "27 days per calendar year.",
      "evidence": [
        {"document": "leave-policy", "quote": "Permanent employees receive 27 days of paid annual leave"}
      ]
    }
  ]
}"""

page("Datasets", "Documents to search, and questions whose evidence is known.")
datasets = load(client.list_datasets)

sample, create = st.columns(2)
with sample, st.container(border=True, height="stretch"):
    st.markdown("**Sample dataset**")
    st.caption("12 short company documents and 40 questions. Loading it again changes nothing.")
    if st.button("Load the sample dataset", type="secondary" if datasets else "primary"):
        with guard():
            finish(f"{client.load_sample().name} is ready.")
with create, st.form("create-dataset", height="stretch"):
    st.markdown("**New dataset**")
    name = st.text_input("Name", max_chars=200)
    description = st.text_input("Description (optional)", max_chars=2000)
    if st.form_submit_button("Create dataset"):
        with guard():
            finish(
                f"Created {client.create_dataset(DatasetCreate(name=name, description=description)).name}."
            )

if not datasets:
    st.info("There are no datasets yet. Load the sample or create your own.", icon=":material/info:")
    st.stop()

st.subheader("All datasets")
table(
    [
        {
            "Name": d.name,
            "Documents": d.document_count,
            "Questions": d.question_count,
            "Version": d.version,
            "Created": when(d.created_at),
            "Description": d.description,
        }
        for d in datasets
    ]
)

dataset = st.selectbox("Open a dataset", datasets, format_func=lambda d: d.name, key="dataset")
documents_tab, questions_tab, delete_tab = st.tabs(["Documents", "Questions", "Delete dataset"])
documents = load(client.list_documents, dataset.id)
questions = load(client.list_questions, dataset.id)
titles = {str(d.id): d.title for d in documents}

with documents_tab:
    if documents:
        table(
            [{"Title": d.title, "Characters": d.char_count, "Added": when(d.created_at)} for d in documents]
        )
        chosen, action = st.columns([3, 1], vertical_alignment="bottom")
        document = chosen.selectbox(
            "Open a document",
            documents,
            index=None,
            format_func=lambda d: d.title,
            placeholder="Choose a document to read or delete",
        )
        if document:
            with action:
                delete_control(
                    "Delete document",
                    f"This deletes **{esc(document.title)}** and raises the dataset version, so new "
                    "experiments cannot be compared with earlier ones. "
                    "A document that a question cites cannot be deleted.",
                    lambda: client.delete_document(dataset.id, document.id),
                    f"Deleted {document.title}.",
                    "delete-document",
                    document.id,
                )
            with guard():
                text = client.get_document(dataset.id, document.id).text
                with st.container(border=True, height=400):
                    st.text(text)
    else:
        st.info("This dataset has no documents yet. Upload some below.", icon=":material/info:")
    # The version goes up with each upload, so a new key empties the form only after success.
    with st.form(f"upload-{dataset.id}-{dataset.version}"):
        files = st.file_uploader(
            "Upload documents",
            ["txt", "md", "pdf"],
            accept_multiple_files=True,
            key=f"files-{dataset.id}-{dataset.version}",
            help="Up to 20 files at once. The file name becomes the title. If one fails, none is stored.",
        )
        if st.form_submit_button("Add to dataset"):
            if not files:
                st.warning("Choose at least one file first.", icon=":material/warning:")
            else:
                with guard(), st.spinner("Uploading and reading the files…"):
                    stored = client.upload_documents(dataset.id, [(f.name, f.getvalue()) for f in files])
                    finish(f"Added {len(stored)} document(s) to {dataset.name}.")

with questions_tab:
    if questions:

        def evidence(question) -> str:
            spans = [
                titles.get(g.document_id, "unknown document")
                + (" (whole document)" if g.start is None else f" ({g.start:,} to {g.end:,})")
                for g in question.gold
            ]
            return "; ".join(spans) or "none, so retrieval is not scored"

        table(
            [
                {
                    "#": number,
                    "Question": q.text,
                    "Reference answer": q.reference_answer or "none, so correctness is not scored",
                    "Evidence (characters)": evidence(q),
                }
                for number, q in enumerate(questions, 1)
            ]
        )
        numbers = {q.id: number for number, q in enumerate(questions, 1)}
        chosen, action = st.columns([3, 1], vertical_alignment="bottom")
        question = chosen.selectbox(
            "Question to delete", questions, format_func=lambda q: f"{numbers[q.id]}. {q.text}"
        )
        with action:
            delete_control(
                "Delete question",
                f"This deletes question {numbers[question.id]}. Past experiments keep their copy, but new "
                "experiments cannot be compared with them.",
                lambda: client.delete_question(dataset.id, question.id),
                "Deleted the question.",
                "delete-question",
                question.id,
            )
    else:
        st.info("This dataset has no questions yet. Import some below.", icon=":material/info:")
    with st.form(f"import-{dataset.id}-{len(questions)}"):
        upload = st.file_uploader(
            "Import questions (JSON)", "json", key=f"questions-{dataset.id}-{len(questions)}"
        )
        with st.expander("File format"):
            st.code(QUESTION_FORMAT, language="json")
            st.markdown(
                "- `document` is the title of a document in this dataset.\n"
                "- `quote` must occur in it exactly once. Without a quote the whole document counts.\n"
                "- `reference_answer` and `evidence` are optional. Scores that need them become `n/a`.\n"
                "- The import adds to the existing questions. If one question is wrong, none is stored."
            )
        if st.form_submit_button("Import"):
            if upload is None:
                st.warning("Choose a JSON file first.", icon=":material/warning:")
            else:
                with guard():
                    body = QuestionsImport.model_validate_json(upload.getvalue())
                    added = client.import_questions(dataset.id, body)
                    finish(f"Added {len(added)} question(s) to {dataset.name}.")

with delete_tab:
    related = sum(e.dataset_id == dataset.id for e in load(client.list_experiments))
    delete_control(
        "Delete this dataset",
        f"This deletes **{esc(dataset.name)}** with its {dataset.document_count} documents, "
        f"{dataset.question_count} questions and search index. It also deletes the {related} experiment(s) "
        "that used it, with all their results. This cannot be undone.",
        lambda: client.delete_dataset(dataset.id),
        f"Deleted {dataset.name}.",
        "delete-dataset",
        dataset.id,
    )
