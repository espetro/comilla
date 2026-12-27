"""Score records: the append-only ledger.

This module is the only writer of score records in the repository. Agents
read `eval/results.jsonl`; they do not write to it. Every row comes from a
harness run, which is what makes it evidence rather than an assertion
(AGENTS.md rule 1, nothing grades itself).

A row is one line of JSON. The required fields are:

``suite_id``      the suite manifest that was run
``model_hash``    SHA-256 of the model file the backend was pointed at
``dataset_hash``  fingerprint of every clip byte plus the references file
``metric``        ``wer``, ``cer`` or ``wer_delta``
``value``         the metric value
``ts``            UTC timestamp, ISO 8601
``command``       the exact backend invocation

The rest is context: normalization version, suite kind, provenance status,
the error breakdown and the gate verdict.
"""

from __future__ import annotations

import json
from pathlib import Path

REQUIRED_FIELDS = (
    "suite_id",
    "model_hash",
    "dataset_hash",
    "metric",
    "value",
    "ts",
    "command",
)


def append_record(results_path: Path, record: dict) -> None:
    """Append one score record. The only write path for score rows."""
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"score record is missing required field(s): {', '.join(missing)}")
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True)
    with results_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_records(results_path: Path) -> list[dict]:
    """Read every recorded score row."""
    path = Path(results_path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(
                f"{path}: score record is missing required field(s): {', '.join(missing)}"
            )
        rows.append(row)
    return rows
