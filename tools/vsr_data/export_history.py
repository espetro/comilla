# /// script
# requires-python = "==3.12.*"
# dependencies = []
# ///
"""Comilla history.jsonl -> the manifest rows it can fill (M4.4, text half only).

    uv run tools/vsr_data/export_history.py --history PATH --out rows.jsonl

History stores no video, so no row is trainable: `video_path` is always null. Filling it needs a
separate, opt-in video capture feature that does not exist. The output holds private dictation
text. Keep it on this Mac and out of git.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROVENANCE_ID = "User-captured pairs (B5/M4 flywheel + future consented video capture)"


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


def row(entry: dict, speaker_id: str | None) -> dict | None:
    text, corrected = entry.get("final_text", ""), False
    for change in entry.get("corrections") or []:
        # A correction replaces the held words, which end the dictation.
        head, found, tail = text.rpartition(change["from"])
        if found and change["from"] != change["to"]:
            text, corrected = head + change["to"] + tail, True
    if not text.strip():
        return None
    out = {
        "video_path": None,
        "transcript": text,
        "language": entry.get("language"),
        "speaker_id": speaker_id,
        "license": "user-owned",
        "provenance_id": PROVENANCE_ID,
        "split": None,
        "history_id": entry["id"],
        "ts": entry.get("ts"),
        "model_version": entry.get("model_version"),
        # Uncorrected text is output of a research-only model, not a label.
        "label_source": "user_corrected" if corrected else "model_output",
    }
    out["missing_fields"] = [k for k in ("video_path", "speaker_id", "split", "language") if not out[k]]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", type=Path, required=True,
                        help="history.jsonl, in ~/Library/Application Support/Comilla/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speaker-id", help="the person who dictated; history does not record it")
    args = parser.parse_args(argv)
    rows = [r for e in entries(args.history) if (r := row(e, args.speaker_id))]
    # O_EXCL: never overwrite, and keep the text readable by the owner only.
    handle = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    corrected = sum(r["label_source"] == "user_corrected" for r in rows)
    print(f"{len(rows)} rows ({corrected} user-corrected, 0 trainable: history has no video)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
