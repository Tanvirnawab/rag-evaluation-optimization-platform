from uuid import UUID

from sqlalchemy.orm import Session, sessionmaker

from rageval.config import Settings
from rageval.contracts import DiagnosticReport
from rageval.diagnostics.agent import run_agent
from rageval.diagnostics.rules import diagnose
from rageval.services.experiments import load_results, read_completed


def diagnose_experiment(
    sessions: sessionmaker[Session], settings: Settings, experiment_id: UUID, *, with_agent: bool
) -> DiagnosticReport:
    with sessions() as session:
        experiment = read_completed(session, experiment_id)
        rows = load_results(session, experiment_id)
    config, summary = experiment.config, experiment.summary
    findings = diagnose(config, summary, [row.result for row in rows], [row.question for row in rows])
    agent = run_agent(config, summary, findings, settings) if with_agent else None
    return DiagnosticReport(experiment_id=experiment_id, findings=findings, agent=agent)
