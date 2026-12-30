"""Addresses, client and content that the end-to-end tests share."""

import os
import time
from dataclasses import dataclass, field
from uuid import uuid4

import httpx
import pytest

from rageval.contracts import ExperimentOut

API_URL = os.environ.get("E2E_API_URL", "http://127.0.0.1:8010")
UI_URL = os.environ.get("E2E_UI_URL", "http://127.0.0.1:8501")
QDRANT_URL = os.environ.get("E2E_QDRANT_URL", "http://127.0.0.1:6335")
RUN_TIMEOUT_S = 600  # Experiments of others run first, and the first run loads the models.


def make_pdf(*pages: str) -> bytes:
    """A real PDF with a cross-reference table and one line of text on each page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("cp1252")
        objects += [
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R"
            b" /Resources << /Font << /F1 3 0 R >> >> >>" % (5 + 2 * i),
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        ]
    pdf, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(pdf)
    count = len(objects) + 1
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % count + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return pdf + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (count, start)


@dataclass
class Api:
    """Thin client that remembers what it created, so that a failed test leaves nothing behind."""

    http: httpx.Client
    tag: str = field(default_factory=lambda: f"e2e-{uuid4().hex[:8]}")
    datasets: list[str] = field(default_factory=list)
    pipelines: list[str] = field(default_factory=list)

    def ok(self, method: str, path: str, status: int = 200, **kwargs) -> httpx.Response:
        response = self.http.request(method, path, **kwargs)
        assert response.status_code == status, (
            f"{method} {path}: {response.status_code} {response.text[:500]}"
        )
        return response

    def dataset(self, name: str = "") -> str:
        body = {"name": f"{self.tag} {name}", "description": "Made by tests/e2e"}
        self.datasets.append(self.ok("POST", "/datasets", 201, json=body).json()["id"])
        return self.datasets[-1]

    def upload(self, dataset_id: str, **files: bytes) -> dict[str, str]:
        """IDs by title. `leave_md=b"..."` becomes `leave.md`."""
        parts = [("files", (".".join(name.rsplit("_", 1)), data)) for name, data in files.items()]
        documents = self.ok("POST", f"/datasets/{dataset_id}/documents", 201, files=parts).json()
        return {document["title"]: document["id"] for document in documents}

    def questions(self, dataset_id: str, *items: dict) -> list[dict]:
        path = f"/datasets/{dataset_id}/questions"
        return self.ok("POST", path, 201, json={"questions": list(items)}).json()

    def pipeline(self, name: str, **config) -> str:
        body = {"name": f"{self.tag} {name}", "config": config}
        self.pipelines.append(self.ok("POST", "/pipelines", 201, json=body).json()["id"])
        return self.pipelines[-1]

    def start(self, dataset_id: str, pipeline_id: str, name: str = "run") -> str:
        body = {"name": f"{self.tag} {name}", "dataset_id": dataset_id, "pipeline_id": pipeline_id}
        started = self.ok("POST", "/experiments", 202, json=body).json()
        assert started["status"] == "queued"
        return started["id"]

    def finished(self, experiment_id: str) -> dict:
        deadline = time.monotonic() + RUN_TIMEOUT_S
        while time.monotonic() < deadline:
            experiment = self.ok("GET", f"/experiments/{experiment_id}").json()
            if experiment["status"] in ("completed", "failed"):
                ExperimentOut.model_validate(experiment)
                return experiment
            time.sleep(0.5)
        pytest.fail(f"still {experiment['status']} after {RUN_TIMEOUT_S} s")

    def run(self, dataset_id: str, pipeline_id: str, name: str = "run") -> dict:
        experiment = self.finished(self.start(dataset_id, pipeline_id, name))
        assert experiment["status"] == "completed", experiment["error"]
        return experiment

    def results(self, experiment_id: str) -> list[dict]:
        return self.ok("GET", f"/experiments/{experiment_id}/results", params={"limit": 200}).json()

    def clean_up(self) -> None:
        deadline = time.monotonic() + RUN_TIMEOUT_S
        for dataset_id in self.datasets:
            # A run that a failed test left behind locks the dataset.
            while self.http.delete(f"/datasets/{dataset_id}").status_code == 409:
                assert time.monotonic() < deadline, f"dataset {dataset_id} is still locked"
                time.sleep(1)
        for pipeline_id in self.pipelines:
            self.http.delete(f"/pipelines/{pipeline_id}")


LEAVE = """# Leave policy

Permanent employees receive 31 days of paid annual leave per calendar year.
Up to 4 unused days carry over, but carried days expire on 15 April.

## Parental leave

New parents receive 22 weeks of paid parental leave. They tell their manager 8 weeks before it starts.
"""
TRAVEL = """Travel rules

Trips above 1,800 euros need the approval of the department head before booking.
Employees travel by train when the journey takes less than five hours.
Hotels cost at most 140 euros per night, or 190 euros in capital cities.
"""
LIFTER = (
    "The K7 lifter carries loads of up to 85 kg and weighs 212 kg.",
    "Replace the hydraulic filter of the K7 lifter every 900 operating hours.",
)
QUOTES = {
    "leave": "Permanent employees receive 31 days of paid annual leave per calendar year.",
    "expiry": "carried days expire on 15 April",
    "approval": "Trips above 1,800 euros need the approval of the department head before booking.",
    "hotel": "Hotels cost at most 140 euros per night",
    "filter": LIFTER[1],
    # Longer than a chunk of the "poor" pipeline, so that one always cuts it.
    "parents": "New parents receive 22 weeks of paid parental leave. "
    "They tell their manager 8 weeks before it starts.",
}
QUESTIONS = [
    {
        "text": "How many days of paid annual leave do permanent employees get?",
        "reference_answer": "31 days per calendar year.",
        "evidence": [{"document": "leave", "quote": QUOTES["leave"]}],
    },
    {
        "text": "When do carried leave days expire, and who approves a trip of 2,000 euros?",
        "reference_answer": "On 15 April. The department head approves the trip.",
        "evidence": [
            {"document": "leave", "quote": QUOTES["expiry"]},
            {"document": "travel", "quote": QUOTES["approval"]},
        ],
    },
    {
        "text": "How often must the hydraulic filter of the K7 be replaced?",
        "reference_answer": "Every 900 operating hours.",
        "evidence": [{"document": "lifter", "quote": QUOTES["filter"]}],
    },
    {
        "text": "What is the highest hotel price per night?",
        "evidence": [{"document": "travel", "quote": QUOTES["hotel"]}],
    },
    {"text": "Which document describes the K7 lifter?", "evidence": [{"document": "lifter"}]},
    {
        "text": "How long is parental leave, and when do parents tell their manager?",
        "evidence": [{"document": "leave", "quote": QUOTES["parents"]}],
    },
    {"text": "Is there a canteen? 🍲", "reference_answer": "The documents do not say."},
]


@dataclass
class Journey:
    api: Api
    dataset_id: str
    documents: dict[str, str]
    questions: list[dict]
    dense: dict
    hybrid: dict
    poor: dict
