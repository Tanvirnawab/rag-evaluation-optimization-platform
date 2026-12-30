import csv
from io import StringIO

from rageval.contracts import ComparisonOut, ExperimentOut

_CSV_COLUMNS = (
    "metric,experiment_id,experiment_name,value,provider,lower_is_better,comparable,is_best,reason".split(",")
)
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def to_csv(comparison: ComparisonOut) -> str:
    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(_CSV_COLUMNS)
    for row in comparison.metrics:
        for experiment in comparison.experiments:
            writer.writerow(
                [
                    row.metric,
                    experiment.id,
                    _csv_text(experiment.name),
                    row.values[experiment.id],
                    row.providers[experiment.id],
                    _csv_bool(row.lower_is_better),
                    _csv_bool(row.comparable),
                    _csv_bool(experiment.id in row.best),
                    _csv_text(row.reason or ""),
                ]
            )
    return out.getvalue()


def _csv_text(text: str) -> str:
    """Keep a spreadsheet from running the text as a formula."""
    return f"'{text}" if text.startswith(_FORMULA_START) else text


def _csv_bool(value: bool) -> str:
    return "true" if value else "false"


def to_markdown(comparison: ComparisonOut) -> str:
    experiments = comparison.experiments
    # Names need not be unique, the numbers are.
    labels = {e.id: f"{number}. {_md(e.name)}" for number, e in enumerate(experiments, start=1)}
    settings = [_settings(e) for e in experiments]
    lines = [
        "# RAG evaluation comparison",
        "",
        "## Experiments",
        "",
        *_table(["", *labels.values()], [[key, *(s[key] for s in settings)] for key in settings[0]]),
        "",
        "## Metrics",
        "",
        "Each value is followed by the provider of the score.",
        "",
        *_table(
            ["Metric", *labels.values(), "Best", "Note"],
            [
                [
                    f"{row.metric} ({'lower' if row.lower_is_better else 'higher'} is better)",
                    *(_value(row.values[id_], row.providers[id_]) for id_ in labels),
                    ", ".join(labels[id_] for id_ in row.best) if row.comparable else "not comparable",
                    _md(row.reason or ""),
                ]
                for row in comparison.metrics
            ],
        ),
    ]
    return "\n".join(lines) + "\n"


def _settings(experiment: ExperimentOut) -> dict[str, str]:
    config = experiment.config.model_dump(mode="json")
    rows = {
        "Experiment ID": experiment.id,
        "Dataset": f"{experiment.dataset_name} (version {experiment.dataset_version})",
        "Pipeline": experiment.pipeline_name,
        "Config hash": experiment.config_hash,
        "embedding_model": config.pop("embedding_model"),
        **{f"{part}.{key}": value for part, values in config.items() for key, value in values.items()},
    }
    return {key: _md(str(value)) for key, value in rows.items()}


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [f"| {' | '.join(row)} |" for row in [header, ["---"] * len(header), *rows]]


def _value(value: float | None, provider: str | None) -> str:
    return "n/a" if value is None else f"{value:.6g} ({provider})"


def _md(text: str) -> str:
    """Text for one table cell. The backslash goes first, or a name could unescape its own pipe."""
    return " ".join(text.splitlines()).replace("\\", "\\\\").replace("|", "\\|")
