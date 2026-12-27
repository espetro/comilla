"""Suite manifests: what is scored, under which provenance and which gate.

A manifest is JSON. It names the clips, the references, the backend that
turns a clip into a hypothesis, and the thresholds that decide a gate.

Manifest fields
---------------
``id``            stable suite id, used in score records and gates.
``title``         human name.
``kind``          one of ``app-smoke``, ``research-reference``,
                  ``runtime-parity``, ``shipping-gate``. See
                  ``docs/eval-plan.md``.
``provenance``    ``{"status": ..., "register": ...}`` where status is one of
                  ``accepted``, ``research-only``, ``candidate``. A
                  ``shipping-gate`` suite must be ``accepted``.
``lang``          language of the references (``en``, ``es``, ...).
``metric``        ``wer`` or ``cer``; defaults to the language default.
``clips_dir``     directory of clips, relative to the manifest.
``references``    JSONL file with one ``{"id", "text"}`` row per clip.
``backend``       ``{"kind": "fixture"|"command", ...}``.
``thresholds``    ``{"max_wer": 0.4}`` style bounds for the gate verdict.
                  Latency bounds are opt-in: ``max_window_latency_ms_37``
                  caps the candidate backend's mean encode-window latency at
                  T=37 and ``max_compare_window_latency_ms_73`` caps the
                  compare backend's; drop the ``_<T>`` suffix to bound every
                  reported window length. See ``docs/eval-plan.md``.
``normalization`` normalization version to use; defaults to the latest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

PROVENANCE_STATUSES = ("accepted", "research-only", "candidate")
SUITE_KINDS = ("app-smoke", "research-reference", "runtime-parity", "shipping-gate")
BACKEND_KINDS = ("fixture", "command")


class ManifestError(ValueError):
    """The manifest is missing something or says something inconsistent."""


@dataclass(frozen=True)
class Backend:
    kind: str
    command: tuple[str, ...] = ()
    args: tuple[str, ...] = ()
    hypotheses: str | None = None  # fixture backend: JSONL of {id, text}
    env: dict[str, str] = field(default_factory=dict)

    def describe(self) -> str:
        if self.kind == "fixture":
            return f"fixture:{self.hypotheses}"
        return " ".join(self.command + self.args)


@dataclass(frozen=True)
class Suite:
    id: str
    title: str
    kind: str
    provenance_status: str
    provenance_register: str
    lang: str
    metric: str
    clips_dir: Path
    references: Path
    backend: Backend
    thresholds: dict[str, float]
    normalization: str | None
    path: Path
    notes: str = ""
    compare: Backend | None = None

    @property
    def is_shipping_gate(self) -> bool:
        return self.kind == "shipping-gate"


def _require(data: dict, key: str, path: Path):
    if key not in data:
        raise ManifestError(f"{path}: missing required field {key!r}")
    return data[key]


def load_manifest(path: Path) -> Suite:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"{path}: manifest must be a JSON object")

    suite_id = str(_require(data, "id", path))
    kind = str(data.get("kind", "app-smoke"))
    if kind not in SUITE_KINDS:
        raise ManifestError(f"{path}: unknown suite kind {kind!r}; expected one of {SUITE_KINDS}")

    provenance = data.get("provenance") or {}
    status = str(provenance.get("status", "candidate"))
    if status not in PROVENANCE_STATUSES:
        raise ManifestError(
            f"{path}: unknown provenance status {status!r}; expected one of {PROVENANCE_STATUSES}"
        )
    if kind == "shipping-gate" and status != "accepted":
        raise ManifestError(
            f"{path}: a shipping-gate suite must be provenance 'accepted', got {status!r}. "
            "Research-only data never gates a shipping artifact (AGENTS.md rule 2)."
        )

    backend_data = data.get("backend") or {}
    backend_kind = str(backend_data.get("kind", "fixture"))
    if backend_kind not in BACKEND_KINDS:
        raise ManifestError(
            f"{path}: unknown backend kind {backend_kind!r}; expected one of {BACKEND_KINDS}"
        )
    command = tuple(str(x) for x in backend_data.get("command", ()))
    args = tuple(str(x) for x in backend_data.get("args", ()))
    if backend_kind == "command" and not command:
        raise ManifestError(f"{path}: a 'command' backend needs a non-empty 'command' list")

    base = path.parent
    clips = base / str(_require(data, "clips_dir", path))
    refs = base / str(_require(data, "references", path))

    thresholds = {str(k): float(v) for k, v in (data.get("thresholds") or {}).items()}

    compare_data = data.get("compare")
    compare: Backend | None = None
    if compare_data:
        compare_kind = str(compare_data.get("kind", "fixture"))
        if compare_kind not in BACKEND_KINDS:
            raise ManifestError(
                f"{path}: unknown compare backend kind {compare_kind!r}; expected one of {BACKEND_KINDS}"
            )
        compare_command = tuple(str(x) for x in compare_data.get("command", ()))
        if compare_kind == "command" and not compare_command:
            raise ManifestError(f"{path}: a 'command' compare backend needs a 'command' list")
        compare = Backend(
            kind=compare_kind,
            command=compare_command,
            args=tuple(str(x) for x in compare_data.get("args", ())),
            hypotheses=compare_data.get("hypotheses"),
            env={str(k): str(v) for k, v in (compare_data.get("env") or {}).items()},
        )

    return Suite(
        id=suite_id,
        title=str(data.get("title", suite_id)),
        kind=kind,
        provenance_status=status,
        provenance_register=str(provenance.get("register", "")),
        lang=str(data.get("lang", "en")),
        metric=str(data.get("metric", "")),
        clips_dir=clips,
        references=refs,
        backend=Backend(
            kind=backend_kind,
            command=command,
            args=args,
            hypotheses=backend_data.get("hypotheses"),
            env={str(k): str(v) for k, v in (backend_data.get("env") or {}).items()},
        ),
        thresholds=thresholds,
        normalization=data.get("normalization"),
        path=path,
        notes=str(data.get("notes", "")),
        compare=compare,
    )


def load_reference_rows(path: Path) -> dict[str, str]:
    """Read a references JSONL file into ``{clip_id: reference_text}``."""
    path = Path(path)
    if not path.exists():
        raise ManifestError(f"references file not found: {path}")
    rows: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"{path}:{number}: invalid JSON: {exc}") from exc
        if "id" not in row or "text" not in row:
            raise ManifestError(f"{path}:{number}: row needs 'id' and 'text'")
        rows[str(row["id"])] = str(row["text"])
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_hash(clips: list[Path], references: Path) -> str:
    """A stable fingerprint of the scored material: clip bytes plus references."""
    digest = hashlib.sha256()
    digest.update(b"comilla-eval-dataset-v1\n")
    for clip in sorted(clips, key=lambda p: p.name):
        digest.update(clip.name.encode("utf-8"))
        digest.update(sha256_file(clip).encode("ascii"))
    digest.update(references.read_bytes())
    return digest.hexdigest()
