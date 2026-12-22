# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""Comilla history.jsonl -> a versioned local export bundle (M4.4, text half only).

    uv run tools/vsr_data/export_history.py --history PATH --out DIR

Writes DIR/manifest.json, DIR/entries.jsonl and DIR/labels/train.csv. History stores no
video, so every row is flagged no_crops and the labels CSV is empty. Filling it needs a
separate opt-in video-capture feature that does not exist. The output holds private
dictation text. Keep it on this Mac and out of git. The app-side exporter
(History.export) also refuses when Record history is off; this command reads the file
you name.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
PROVENANCE_ID = "User-captured pairs (B5/M4 flywheel + future consented video capture)"
CHECKPOINT_LABEL = "research-only"
CROP_STATUS = "no_crops"
LABELS_CSV = "labels/train.csv"
LABELS_FORMAT = "dataset,rel_path,input_length,token_id_str"
NO_CROPS_NOTE = (
    "Crop pairs require a future opt-in video-capture feature that does not exist. "
    "History stores no video. Every row is flagged no_crops."
)
NOT_TRAINABLE = (
    "History stores no video, and uncorrected text is output of a research-only model."
)


def entries(history: Path) -> list[dict]:
    """The last line for an id wins. A line cut short by a crash is ignored."""
    latest = {}
    for line in history.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
            latest[entry["id"]] = entry
        except (ValueError, KeyError, TypeError):
            continue
    return list(latest.values())


def apply_corrections(text: str, corrections: list) -> tuple[str, bool]:
    changed = False
    for change in corrections or []:
        source, dest = change.get("from", ""), change.get("to", "")
        if not source or source == dest:
            continue
        head, found, tail = text.rpartition(source)
        if found:
            text, changed = head + dest + tail, True
    return text, changed


def row(entry: dict, speaker_id: str | None) -> dict:
    original = entry.get("final_text") or ""
    text, corrected = apply_corrections(original, entry.get("corrections") or [])
    missing = [field for field in ("video_path", "speaker_id", "split", "duration_ms")
               if field != "speaker_id" or not speaker_id]
    return {
        "id": entry["id"],
        "ts": entry.get("ts"),
        "language": entry.get("language"),
        "original": original,
        "corrected": text if corrected else None,
        "latency_ms": entry.get("latency_ms"),
        "duration_ms": None,
        "model_id": entry.get("model_version"),
        "crop_status": CROP_STATUS,
        "label_source": "user_corrected" if corrected else "model_output",
        "transcript": text,
        "video_path": None,
        "speaker_id": speaker_id,
        "split": None,
        "license": "user-owned",
        "provenance_id": PROVENANCE_ID,
        "missing_fields": missing,
    }


def write_private(path: Path, data: str) -> None:
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(data)


def bundle(rows: list[dict], learns: bool | None = None) -> dict:
    stamps = [r["ts"] for r in rows if r.get("ts")]
    corrected = sum(r["label_source"] == "user_corrected" for r in rows)
    return {
        "schema_version": SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "entries": len(rows),
            "corrected": corrected,
            "no_crops": len(rows),
            "with_crops": 0,
        },
        "date_range": {"earliest": min(stamps), "latest": max(stamps)} if stamps else None,
        "consent": {
            "history_enabled": True,
            "learn_from_history": bool(learns),
            "video_capture": False,
            "local_only": True,
        },
        "provenance": {
            "checkpoint_label": CHECKPOINT_LABEL,
            "trainable": False,
            "reason": NOT_TRAINABLE,
            "register_id": PROVENANCE_ID,
        },
        "crops": {
            "status": CROP_STATUS,
            "note": NO_CROPS_NOTE,
            "labels_csv": LABELS_CSV,
            "labels_format": LABELS_FORMAT,
            "labels_rows": 0,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", type=Path, required=True,
                        help="history.jsonl, in ~/Library/Application Support/Comilla/")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the export bundle")
    parser.add_argument("--speaker-id", help="the person who dictated; history does not record it")
    args = parser.parse_args(argv)
    if args.out.exists():
        print(f"{args.out} already exists", file=sys.stderr)
        return 1
    rows = [row(e, args.speaker_id) for e in entries(args.history)]
    os.makedirs(args.out, mode=0o700)
    os.makedirs(args.out / "labels", mode=0o700)
    write_private(args.out / "manifest.json", json.dumps(bundle(rows), indent=2, sort_keys=True) + "\n")
    write_private(
        args.out / "entries.jsonl",
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
    )
    write_private(args.out / "labels" / "train.csv", "")
    corrected = sum(r["label_source"] == "user_corrected" for r in rows)
    print(f"{len(rows)} rows ({corrected} user-corrected, 0 with crops: history has no video)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
