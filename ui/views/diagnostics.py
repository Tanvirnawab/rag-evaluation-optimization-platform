import streamlit as st

from rageval.contracts import AgentDiagnosis, Evidence, ExperimentOut, Finding, PipelineCreate
from ui import client
from ui.common import (
    PROVIDERS,
    esc,
    experiment_label,
    finish,
    flat_config,
    format_value,
    guard,
    load,
    metric_label,
    page,
    table,
)

SEVERITY = {
    "high": ("High", "error", "red"),
    "medium": ("Medium", "warning", "orange"),
    "low": ("Low", "info", "blue"),
}

page("Diagnostics", "What holds an experiment back, with the evidence and a suggested fix.")
completed = {e.id: e for e in load(client.list_experiments) if e.status == "completed"}
if not completed:
    st.info("Diagnostics need a completed experiment. There is none yet.", icon=":material/info:")
    st.page_link("views/experiments.py", label="Go to Experiments", icon=":material/science:")
    st.stop()

experiment = completed[
    st.selectbox(
        "Experiment", list(completed), format_func=lambda i: experiment_label(completed[i]), key="diagnosed"
    )
]


def provider_of(experiment: ExperimentOut, metric: str) -> str:
    scored = experiment.summary.metrics.get(metric) if experiment.summary else None
    return PROVIDERS[scored.provider] if scored else "Measured"


def show_evidence(finding: Finding, texts: dict[str, str]) -> None:
    def threshold(item: Evidence) -> str:
        return "none" if item.threshold is None else format_value(item.metric, item.threshold)

    table(
        [
            {
                "Metric": metric_label(item.metric),
                "Value": format_value(item.metric, item.value),
                "Threshold": threshold(item),
                "Scored by": provider_of(experiment, item.metric),
                "Questions": len(item.question_ids) or "all",
            }
            for item in finding.evidence
        ],
        height="content",
    )
    # A dict keeps the order and drops questions that several evidence rows share.
    ids = list(dict.fromkeys(i for item in finding.evidence for i in item.question_ids))
    if not ids:
        return
    chosen, action = st.columns([3, 1], vertical_alignment="bottom")
    numbers = {i: n for n, i in enumerate(ids, 1)}
    question_id = chosen.selectbox(
        f"Affected questions ({len(ids)})",
        ids,
        format_func=lambda i: f"{numbers[i]}. {texts.get(i, i)}",
        key=f"question-{finding.code}",
    )
    if action.button("Open question", key=f"open-{finding.code}", icon=":material/open_in_new:"):
        # These are the widget keys of the Experiments page.
        st.session_state["experiment"] = experiment.id
        st.session_state[f"scope-{experiment.id}"] = "All questions"
        st.session_state[f"question-{experiment.id}-All questions"] = question_id
        st.switch_page("views/experiments.py")


def show_suggestion(finding: Finding) -> None:
    before, after = flat_config(experiment.config), flat_config(finding.suggested_config)
    st.markdown("**Suggested settings**")
    table(
        [
            {"Setting": name, "Now": before[name], "Suggested": after[name]}
            for name in after
            if after[name] != before[name]
        ],
        height="content",
    )
    with st.form(f"suggest-{finding.code}", border=False):
        default = f"{experiment.pipeline_name[:150]} + {finding.code}"[:200]
        name = st.text_input("Name of the new pipeline", default, 200)
        if st.form_submit_button("Create pipeline from the suggested config"):
            with guard():
                body = PipelineCreate(name=name, config=finding.suggested_config)
                finish(f"Created {client.create_pipeline(body).name}. Run it in Experiments to test the fix.")


def show_agent(agent: AgentDiagnosis) -> None:
    if not agent.available:
        st.info("The LLM agent is not available, so there is no agent analysis.", icon=":material/info:")
        st.text(f"Reason: {agent.reason or 'none was given'}")
        return
    st.caption("Written by an LLM. The platform checked the cited values, not the wording.")
    st.text(agent.summary or "The agent gave no summary.")
    if agent.recommendations:
        st.markdown("**Recommendations**")
        for number, text in enumerate(agent.recommendations, 1):
            st.text(f"{number}. {text}")
    if agent.cited_metrics:
        st.markdown("**Cited values that match the database**")
        table(
            [
                {
                    "Metric": metric_label(name),
                    "Value": format_value(name, value),
                    "Scored by": provider_of(experiment, name),
                }
                for name, value in agent.cited_metrics.items()
            ],
            height="content",
        )
    if agent.rejected_claims:
        count = len(agent.rejected_claims)
        st.warning(
            f"{count} claim(s) rejected: the cited values do not match the database. Do not rely on them.",
            icon=":material/warning:",
        )
        for claim in agent.rejected_claims:
            st.text(f"✗ {claim}")


st.subheader("Findings")
findings = load(client.diagnose, experiment.id).findings
if not findings:
    st.success("No rule fired for this experiment.", icon=":material/check_circle:")
elif any(item.question_ids for finding in findings for item in finding.evidence):
    rows = load(client.list_results, experiment.id, experiment.progress_done)
    texts = {row.question.id: row.question.text for row in rows}
else:
    texts = {}
for finding in findings:
    with st.container(border=True):
        label, icon, color = SEVERITY[finding.severity]
        st.badge(f"{label} severity", icon=f":material/{icon}:", color=color)
        st.markdown(f"**{esc(finding.title)}**")
        st.text(finding.explanation)
        st.markdown("**What to do**")
        st.text(finding.recommendation)
        show_evidence(finding, texts)
        if finding.suggested_config:
            show_suggestion(finding)

st.subheader("LLM agent")
st.caption(
    "Optional. The agent reads the findings above and makes a paid LLM call. Its answer is not stored."
)
if st.button("Ask the LLM agent", icon=":material/smart_toy:"):
    with guard(), st.spinner("Asking the agent. This can take up to 200 seconds…"):
        st.session_state["agent"] = (experiment.id, client.diagnose(experiment.id, with_agent=True).agent)
asked_for, agent = st.session_state.get("agent", (None, None))
if asked_for == experiment.id and agent:
    show_agent(agent)
