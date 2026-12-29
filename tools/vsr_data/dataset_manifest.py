"""Cropped clips + provenance register -> accepted-dataset manifest and the M3.5 suite.

    python3 tools/vsr_data/dataset_manifest.py DATA_ROOT [--out FILE] [--suite SUITE.json]

DATA_ROOT holds any number of crop_video.py output directories. Contract: README.md.
Stdlib only. ffmpeg is needed only once the suite has enough clips to be written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from register import REGISTER, SAFE_ID, corpus_statuses, dataset_name, is_accepted  # noqa: E402

SCHEMA_VERSION = 1
SPLIT_SALT = "comilla-split-v1"  # changing this or the shares reshuffles the held-out set
TEST_SHARE = 0.10
VAL_SHARE = 0.05
FPS = 25
MIN_CLIPS = 50  # below either floor the suite stays empty; override in the suite's data block
MIN_SPEAKERS = 10
CROP_BYTES = 88 * 88
MARKER = ".generated-by-dataset-manifest"
# A second check behind the register: a clip whose own licence says this never gets in.
BLOCKED_LICENSE = re.compile(
    r"\b(?:NC|SA|ND|[AL]?GPL)\b|(?i:non-?commercial|research|share-?alike|no-?deriv)")
REQUIRED = ("clip_id", "crop_path", "text", "language", "speaker_id", "license", "provenance_id")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refusal(row: dict, statuses: dict[str, str]) -> str | None:
    if row.get("unlabeled"):  # ssl_pool.py output is for pretraining only
        return "unlabeled SSL pool clip"
    bad = [f for f in REQUIRED if not isinstance(row.get(f), str) or not row[f].strip()]
    if bad:
        return f"missing {', '.join(bad)}"
    status = statuses.get(row["provenance_id"])
    if status is None:
        return "no Corpora row in the provenance register"
    if not is_accepted(status):
        return f"register status is {status!r}"
    if BLOCKED_LICENSE.search(row["license"]):
        return f"clip licence {row['license']!r} is not allowed"
    if not SAFE_ID.fullmatch(row["clip_id"]):
        return "unsafe clip_id"
    if type(row.get("frames")) is not int or row["frames"] <= 0:
        return "missing frames"
    return None


def scan(root: Path, statuses: dict[str, str]) -> tuple[list[dict], list[dict], int]:
    """Returns (accepted clips without splits, excluded, raw rows that were never cropped)."""
    root = root.resolve()
    clips, excluded, raw, listed = [], [], 0, set()
    ids, contents = set(), set()
    for manifest in sorted(root.rglob("manifest.jsonl")):
        for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            where = f"{manifest.relative_to(root)}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{where}: invalid JSON: {exc}") from exc
            if "crop_path" not in row:  # a fetch work directory, before crop_video.py
                raw += 1
                continue
            crop = (manifest.parent / str(row["crop_path"])).resolve()
            listed.add(crop)
            clip_id = digest = ""
            reason = refusal(row, statuses)
            if reason is None and not (crop.is_relative_to(root) and crop.is_file()):
                reason = "crop file not found under the data root"
            if reason is None:
                clip_id = f"{dataset_name(row['provenance_id'])}/{row['clip_id']}"
                digest = sha256(crop)
                if clip_id in ids or digest in contents:
                    reason = "duplicate clip"
            if reason:
                excluded.append({"where": where, "clip_id": row.get("clip_id"),
                                 "source": row.get("provenance_id"), "reason": reason})
                continue
            ids.add(clip_id)
            contents.add(digest)
            clips.append({
                "id": clip_id,
                "source": row["provenance_id"],
                "license": row["license"],
                "provenance_row": {"name": row["provenance_id"],
                                   "status": statuses[row["provenance_id"]]},
                "language": row["language"],
                "speaker_id": row["speaker_id"],
                "video_id": row.get("video_id"),
                "caption_kind": row.get("caption_kind"),
                "frames": row["frames"],
                "path": crop.relative_to(root).as_posix(),
                "sha256": digest,
                "text": row["text"],
            })
    for crop in sorted(root.rglob("*_video/*.mp4")):
        if crop.resolve() not in listed:
            excluded.append({"where": crop.relative_to(root).as_posix(), "clip_id": crop.stem,
                             "source": None, "reason": "crop has no manifest row"})
    return sorted(clips, key=lambda c: c["id"]), excluded, raw


def assign_splits(clips: list[dict], test_share: float = TEST_SHARE,
                  val_share: float = VAL_SHARE) -> None:
    """Holds out whole speakers. Clips that share a source video stay together.

    A group is held out if any of its speakers hashes into the held-out range, so new data
    can move a speaker from train into test but never out of test.
    """
    parent: dict[tuple, tuple] = {}

    def find(key):
        while parent.setdefault(key, key) != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for clip in clips:
        speaker = find(("speaker", clip["source"], clip["speaker_id"]))
        if clip["video_id"]:
            parent[find(("video", clip["source"], clip["video_id"]))] = speaker
    lowest: dict[tuple, float] = {}
    for clip in clips:
        key = f"{SPLIT_SALT}\0{clip['source']}\0{clip['speaker_id']}".encode()
        draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        group = find(("speaker", clip["source"], clip["speaker_id"]))
        lowest[group] = min(draw, lowest.get(group, 1.0))
    for clip in clips:
        draw = lowest[find(("speaker", clip["source"], clip["speaker_id"]))]
        clip["split"] = ("test" if draw < test_share
                         else "val" if draw < test_share + val_share else "train")


def totals(clips: list[dict]) -> dict:
    frames = sum(c["frames"] for c in clips)
    return {"clips": len(clips), "speakers": len({(c["source"], c["speaker_id"]) for c in clips}),
            "frames": frames, "hours": round(frames / FPS / 3600, 4),
            "splits": dict(sorted(Counter(c["split"] for c in clips).items()))}


def build(root: Path, register: Path = REGISTER, test_share: float = TEST_SHARE,
          val_share: float = VAL_SHARE) -> dict:
    """The same data and register always give the same bytes: no timestamps."""
    clips, excluded, raw = scan(root, corpus_statuses(register))
    assign_splits(clips, test_share, val_share)
    canonical = json.dumps(clips, sort_keys=True, ensure_ascii=False).encode()
    return {
        "schema_version": SCHEMA_VERSION,
        "version": hashlib.sha256(canonical).hexdigest()[:16],
        "split_policy": {"unit": "speaker, joined by source video", "salt": SPLIT_SALT,
                         "test_share": test_share, "val_share": val_share},
        "totals": totals(clips),
        "sources": {source: totals([c for c in clips if c["source"] == source])
                    for source in sorted({c["source"] for c in clips})},
        "uncropped_rows": raw,
        "clips": clips,
        "excluded": excluded,
    }


def held_back(clip: dict, lang: str) -> str | None:
    """Why an accepted clip may not be in the shipping gate."""
    if clip["split"] != "test":
        return "not in the held-out split"
    if clip["language"] != lang:
        return "other language"
    if "bootstrap only" in clip["provenance_row"]["status"]:
        return "bootstrap-only source"
    # A reference made by speech recognition would score the model against another model.
    if clip["caption_kind"] == "auto" or (
            clip["source"] == "YouTube-Commons" and clip["caption_kind"] != "subs"):
        return "reference is not a manual caption"
    return None


def write_gray(source: Path, target: Path, frames: int) -> None:
    """The centre 88x88 of the 96x96 training crop, which is what the device feeds the model."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-vf", "crop=88:88:4:4",
                    "-f", "rawvideo", "-pix_fmt", "gray", str(target)], check=True)
    if target.stat().st_size != frames * CROP_BYTES:
        raise SystemExit(f"{source}: expected {frames} frames of 96x96 video")


def write_suite(dataset: dict, root: Path, suite_path: Path) -> dict:
    """Fills or empties the suite's clips and references, and records why in its data block.

    With too few clips there is no clips directory, so eval/run.py fails the run and writes
    no score record.
    """
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    clips_dir = suite_path.parent / suite["clips_dir"]
    references = suite_path.parent / suite["references"]
    previous = suite.get("data", {})
    min_clips = previous.get("min_clips", MIN_CLIPS)
    min_speakers = previous.get("min_speakers", MIN_SPEAKERS)

    eligible, reasons = [], Counter()
    for clip in dataset["clips"]:
        reason = held_back(clip, suite["lang"])
        if reason:
            reasons[reason] += 1
        else:
            eligible.append(clip)
    speakers = len({(c["source"], c["speaker_id"]) for c in eligible})
    ready = bool(eligible) and len(eligible) >= min_clips and speakers >= min_speakers

    if clips_dir.exists():
        if not (clips_dir / MARKER).is_file() and any(clips_dir.iterdir()):
            raise SystemExit(f"{clips_dir} has files this tool did not write; move them away")
        shutil.rmtree(clips_dir)
    rows = []
    if ready:
        clips_dir.mkdir(parents=True)
        (clips_dir / MARKER).touch()
        for clip in eligible:
            name = clip["id"].replace("/", "--")
            write_gray(root / clip["path"], clips_dir / f"{name}.gray", clip["frames"])
            rows.append({"id": name, "text": clip["text"]})
    references.parent.mkdir(parents=True, exist_ok=True)
    references.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                          encoding="utf-8")

    suite["data"] = {
        "status": "ready" if ready else "insufficient-data",
        "dataset_version": dataset["version"],
        "eligible_clips": len(eligible),
        "eligible_speakers": speakers,
        "min_clips": min_clips,
        "min_speakers": min_speakers,
        "held_back": dict(sorted(reasons.items())),
        "clips": [r["id"] for r in rows],
    }
    suite_path.write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return suite["data"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--out", type=Path, help="default: DATA_ROOT/dataset-manifest.json")
    parser.add_argument("--suite", type=Path, help="suite manifest to fill from the held-out split")
    parser.add_argument("--register", type=Path, default=REGISTER)
    parser.add_argument("--test-share", type=float, default=TEST_SHARE,
                        help="held-out draw band for test speakers")
    parser.add_argument("--val-share", type=float, default=VAL_SHARE,
                        help="held-out draw band for val speakers, after test_share")
    args = parser.parse_args(argv)
    if not args.data_root.is_dir():
        parser.error(f"{args.data_root} is not a directory")
    if not 0 <= args.test_share < 1 or not 0 <= args.val_share < 1 \
            or args.test_share + args.val_share >= 1:
        parser.error("shares must satisfy 0 <= test < 1, 0 <= val < 1, test + val < 1")

    dataset = build(args.data_root, args.register, args.test_share, args.val_share)
    out = args.out or args.data_root / "dataset-manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    t = dataset["totals"]
    print(f"{out}: version {dataset['version']}, {t['clips']} clips, {t['hours']} h, "
          f"splits {t['splits']}, {len(dataset['excluded'])} excluded")
    for reason, count in sorted(Counter(e["reason"] for e in dataset["excluded"]).items()):
        print(f"  excluded {count}: {reason}", file=sys.stderr)
    if args.suite:
        data = write_suite(dataset, args.data_root, args.suite)
        print(f"{args.suite}: {data['status']}, {data['eligible_clips']}/{data['min_clips']} clips, "
              f"{data['eligible_speakers']}/{data['min_speakers']} speakers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
