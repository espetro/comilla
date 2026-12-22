"""Reads docs/provenance-register.md. Stdlib only, so every data tool can gate on it."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "docs" / "provenance-register.md"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def corpus_statuses(register: Path) -> dict[str, str]:
    """Dataset name -> status, from the tables under '## Corpora' only."""
    statuses, inside, column = {}, False, None
    for line in register.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside, column = line.startswith("## Corpora"), None
        elif inside and line.startswith("|"):
            cells = [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]
            if "Status" in cells:
                column = cells.index("Status")
            elif column is not None and len(cells) > column and set(cells[0]) - set("-: "):
                statuses[cells[0]] = cells[column].replace("*", "")
    return statuses


def is_accepted(status: str) -> bool:
    """'accepted' or 'accepted (...)'. Not 'accepted as audio source'."""
    return status == "accepted" or status.startswith("accepted (")


def dataset_name(provenance_id: str) -> str:
    """One output dataset per register row, so attribution stays separable."""
    ascii_name = unicodedata.normalize("NFKD", provenance_id).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")
