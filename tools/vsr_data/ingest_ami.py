# /// script
# requires-python = ">=3.11"
# ///
"""AMI Meeting Corpus first slice: closeup AVI + manual words -> crop_video.py manifest.

    uv run tools/vsr_data/ingest_ami.py download DST [--meetings ES2002a ...]
    uv run tools/vsr_data/ingest_ami.py manifest DST DST/crop-manifest.jsonl

Uses the public Edinburgh mirror (low-res Closeup1-4.avi) and ami_public_manual annotations.
Utterances longer than 16 s are split on silence so crop_video.py stays under 400 frames.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

MIRROR = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
ANNOT_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
PROVENANCE_ID = "AMI Meeting Corpus"
LICENSE = "CC BY 4.0"
MAX_UTT_S = 15.5
DEFAULT_MEETINGS = (
    "ES2002a", "ES2002b", "ES2002c", "ES2002d",
    "ES2003a", "ES2003b", "ES2003c", "ES2003d",
)
NS = {
    "nite": "http://nite.sourceforge.net/",
}


def fetch(url: str, dest: Path, *, retries: int = 6) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"have {dest.name} ({dest.stat().st_size} bytes)", file=sys.stderr)
        return
    print(f"get {url}", file=sys.stderr)
    part = dest.with_suffix(dest.suffix + ".part")
    cmd = ["curl", "-fL", "--retry", str(max(1, retries)), "--retry-delay", "10",
           "--connect-timeout", "30", "-A", "comilla-vsr-data/0.1",
           "-C", "-", "-o", str(part), url]
    try:
        subprocess.run(cmd, check=True)
        if not part.is_file() or part.stat().st_size == 0:
            raise OSError(f"empty download {url}")
        part.replace(dest)
        return
    except (subprocess.CalledProcessError, OSError) as err:
        print(f"curl failed ({err}); urllib fallback", file=sys.stderr)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "comilla-vsr-data/0.1"})
            with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            if part.is_file() and part.stat().st_size > 0:
                part.replace(dest)
                return
            raise OSError("empty body")
        except urllib.error.HTTPError as err:
            last = err
            if err.code == 404:
                raise
            wait = min(60, 8 * (attempt + 1))
            print(f"retry {attempt + 1}/{retries} after {wait}s: {err}", file=sys.stderr)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last = err
            wait = min(60, 8 * (attempt + 1))
            print(f"retry {attempt + 1}/{retries} after {wait}s: {err}", file=sys.stderr)
            time.sleep(wait)
    raise last or OSError(url)


def download_annotations(dst: Path) -> Path:
    zpath = dst / "annotations" / "ami_public_manual_1.6.2.zip"
    fetch(ANNOT_URL, zpath)
    unpacked = dst / "annotations" / "manual"
    marker = unpacked / ".unpacked"
    if not marker.is_file():
        unpacked.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(unpacked)
        marker.write_text("ok\n")
    return unpacked


def headset_wav(dst: Path, meeting: str, letter: str) -> Path:
    """AMI mirror names: ES2002a.Headset-0.wav for agent A (channel 0)."""
    channel = "ABCD".index(letter)
    return dst / "audio" / meeting / f"{meeting}.Headset-{channel}.wav"


def download_meeting(dst: Path, meeting: str) -> None:
    video = dst / "video" / meeting
    video.mkdir(parents=True, exist_ok=True)
    for n in range(1, 5):
        name = f"{meeting}.Closeup{n}.avi"
        try:
            fetch(f"{MIRROR}/{meeting}/video/{name}", video / name, retries=8)
        except (OSError, urllib.error.HTTPError) as err:
            print(f"skip {name}: {err}", file=sys.stderr)
    audio = dst / "audio" / meeting
    audio.mkdir(parents=True, exist_ok=True)
    for letter in "ABCD":
        path = headset_wav(dst, meeting, letter)
        url = f"{MIRROR}/{meeting}/audio/{path.name}"
        try:
            fetch(url, path, retries=4)
        except (OSError, urllib.error.HTTPError) as err:
            print(f"skip {path.name}: {err}", file=sys.stderr)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_words(path: Path) -> list[dict]:
    tree = ET.parse(path)
    words = []
    for node in tree.getroot().iter():
        if local_name(node.tag) != "w":
            continue
        start = node.attrib.get("starttime") or node.attrib.get("startTime")
        end = node.attrib.get("endtime") or node.attrib.get("endTime")
        if start is None or end is None:
            continue
        text = (node.text or "").strip()
        if not text or text in {".", ",", "?", "!"}:
            continue
        punc = node.attrib.get("punc")
        if punc in {"true", "1"}:
            continue
        words.append({"start": float(start), "end": float(end), "text": text})
    words.sort(key=lambda w: w["start"])
    return words


def parse_camera_map(path: Path) -> dict[str, dict[str, int]]:
    """AMI corpusResources/meetings.xml: meeting -> speaker letter -> closeup number.

    The camera-to-seat assignment is meeting-specific. In particular it is not
    the historical Closeup1=A ... Closeup4=D assumption: ES2002d swaps several
    seats. Missing or incomplete assignments fail closed because using the
    wrong camera pairs one speaker's audio with another person's video.
    """
    if not path.is_file():
        raise SystemExit(f"no AMI meetings metadata at {path}")
    root = ET.parse(path).getroot()
    meetings: dict[str, dict[str, int]] = {}
    for meeting in root.iter():
        if local_name(meeting.tag) != "meeting":
            continue
        observation = meeting.attrib.get("observation")
        if not observation:
            continue
        speakers: dict[str, int] = {}
        for speaker in meeting:
            if local_name(speaker.tag) != "speaker":
                continue
            agent = speaker.attrib.get("nxt_agent", "").strip().upper()
            camera = speaker.attrib.get("camera", "").strip()
            if not agent or not camera:
                continue
            try:
                number = int(camera.removeprefix("Closeup"))
            except ValueError:
                raise SystemExit(f"{observation} {agent}: unparsable camera {camera!r}")
            speakers[agent] = number
        if speakers:
            meetings[observation] = speakers
    return meetings


def parse_movements(path: Path) -> list[dict]:
    """AMI movement annotation spans, used as a conservative face-quality prior."""
    if not path.is_file():
        return []
    spans = []
    for node in ET.parse(path).getroot().iter():
        if local_name(node.tag) != "movement":
            continue
        start, end, kind = node.attrib.get("starttime"), node.attrib.get("endtime"), node.attrib.get("type")
        if start is None or end is None or not kind:
            continue
        spans.append({"start": float(start), "end": float(end), "type": kind})
    return sorted(spans, key=lambda row: row["start"])


def parse_segments(path: Path) -> list[tuple[float, float]]:
    if not path.is_file():
        return []
    tree = ET.parse(path)
    spans = []
    for node in tree.getroot().iter():
        if local_name(node.tag) != "segment":
            continue
        start = node.attrib.get("transcriber_start") or node.attrib.get("starttime")
        end = node.attrib.get("transcriber_end") or node.attrib.get("endtime")
        if start is None or end is None:
            continue
        spans.append((float(start), float(end)))
    return sorted(spans)


def words_in(words: list[dict], start: float, end: float) -> str:
    picked = [w["text"] for w in words if w["start"] >= start - 0.05 and w["end"] <= end + 0.05]
    return " ".join(picked)


def split_long(start: float, end: float, words: list[dict]) -> list[tuple[float, float]]:
    if end - start <= MAX_UTT_S:
        return [(start, end)]
    inside = [w for w in words if w["start"] >= start - 0.05 and w["end"] <= end + 0.05]
    cuts = [start]
    last = start
    for word in inside:
        if word["start"] - last >= MAX_UTT_S:
            cuts.append(word["start"])
            last = word["start"]
    cuts.append(end)
    spans = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a >= 0.4:
            spans.append((a, b))
    return spans or [(start, min(end, start + MAX_UTT_S))]


def find_words_dir(root: Path) -> Path | None:
    for candidate in root.rglob("words"):
        if candidate.is_dir():
            return candidate
    return None


def find_segments_dir(root: Path) -> Path | None:
    for candidate in root.rglob("segments"):
        if candidate.is_dir():
            return candidate
    return None


def build_manifest(dst: Path, meetings: list[str]) -> list[dict]:
    annot = dst / "annotations" / "manual"
    words_dir = find_words_dir(annot)
    segs_dir = find_segments_dir(annot)
    if words_dir is None:
        raise SystemExit(f"no words/ under {annot}")
    camera_maps = parse_camera_map(annot / "corpusResources" / "meetings.xml")
    rows = []
    for meeting in meetings:
        camera_map = camera_maps.get(meeting)
        if camera_map is None:
            raise SystemExit(f"{meeting}: no speaker-camera mapping in meetings.xml")
        for letter in "ABCD":
            n = camera_map.get(letter)
            if n is None:
                print(f"skip {meeting}_{letter}: no camera assignment", file=sys.stderr)
                continue
            video = dst / "video" / meeting / f"{meeting}.Closeup{n}.avi"
            if not video.is_file():
                continue
            wpath = words_dir / f"{meeting}.{letter}.words.xml"
            if not wpath.is_file():
                matches = list(words_dir.glob(f"{meeting}.{letter}.words.xml"))
                wpath = matches[0] if matches else None
            if wpath is None:
                continue
            words = parse_words(wpath)
            spath = (segs_dir / f"{meeting}.{letter}.segments.xml") if segs_dir else None
            spans = parse_segments(spath) if spath and spath.is_file() else []
            if not spans and words:
                spans = [(words[0]["start"], words[-1]["end"])]
            speaker = f"{meeting}_{letter}"
            for index, (start, end) in enumerate(spans, 1):
                for part_i, (a, b) in enumerate(split_long(start, end, words), 1):
                    text = words_in(words, a, b)
                    if len(text.split()) < 2:
                        continue
                    clip_id = f"{speaker}_u{index:04d}p{part_i}"
                    rows.append({
                        "video_path": str(video.resolve()),
                        "transcript": text,
                        "language": "en",
                        "speaker_id": speaker,
                        "license": LICENSE,
                        "provenance_id": PROVENANCE_ID,
                        "split": "train",
                        "clip_id": clip_id,
                        "section": [round(a, 3), round(b, 3)],
                    })
    return rows


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def cut_row(row: dict, dst: Path) -> dict | None:
    """Cut one utterance to AV1+FLAC so crop_video.py never sees a 1-hour closeup."""
    section = row.get("section")
    if not section:
        return row
    start, end = float(section[0]), float(section[1])
    duration = end - start
    if duration < 0.4:
        return None
    out = dst / "sections" / f"{row['clip_id']}.mkv"
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        video = Path(row["video_path"])
        letter = row["speaker_id"].rsplit("_", 1)[-1]
        meeting = row["speaker_id"].rsplit("_", 1)[0]
        wav = headset_wav(dst, meeting, letter)
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video)]
        if wav.is_file():
            cmd += ["-ss", f"{start:.3f}", "-i", str(wav), "-t", f"{duration:.3f}",
                    "-map", "0:v:0", "-map", "1:a:0"]
        else:
            cmd += ["-t", f"{duration:.3f}"]
        cmd += ["-c:v", "libsvtav1", "-crf", "30", "-preset", "8",
                "-c:a", "flac", "-ar", "16000", "-ac", "1", str(out)]
        # crop_video.py / OpenCV needs a decodeable file; keep an H.264+PCM twin.
        twin = out.with_suffix(".mp4")
        twin_cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video)]
        if wav.is_file():
            twin_cmd += ["-ss", f"{start:.3f}", "-i", str(wav), "-t", f"{duration:.3f}",
                         "-map", "0:v:0", "-map", "1:a:0"]
        else:
            twin_cmd += ["-t", f"{duration:.3f}"]
        twin_cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                     "-c:a", "pcm_s16le", str(twin)]
        try:
            subprocess.run(cmd, check=True)
            subprocess.run(twin_cmd, check=True)
        except subprocess.CalledProcessError as err:
            print(f"skip {row['clip_id']}: ffmpeg {err}", file=sys.stderr)
            return None
    twin = out.with_suffix(".mp4")
    cut = {k: v for k, v in row.items() if k != "section"}
    cut["video_path"] = str((twin if twin.is_file() else out).resolve())
    return cut


def cut_manifest(dst: Path, rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        cut = cut_row(row, dst)
        if cut:
            out.append(cut)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download")
    d.add_argument("dst", type=Path)
    d.add_argument("--meetings", nargs="*", default=list(DEFAULT_MEETINGS))
    m = sub.add_parser("manifest")
    m.add_argument("dst", type=Path)
    m.add_argument("out", type=Path)
    m.add_argument("--meetings", nargs="*", default=list(DEFAULT_MEETINGS))
    c = sub.add_parser("cut")
    c.add_argument("dst", type=Path)
    c.add_argument("manifest", type=Path)
    c.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command == "download":
        download_annotations(args.dst)
        for meeting in args.meetings:
            download_meeting(args.dst, meeting)
        print(json.dumps({"dst": str(args.dst), "meetings": args.meetings}))
        return 0
    if args.command == "cut":
        rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
        cut = cut_manifest(args.dst, rows)
        dump_jsonl(args.out, cut)
        print(json.dumps({"rows": len(cut), "out": str(args.out)}))
        return 0 if cut else 1
    rows = build_manifest(args.dst, args.meetings)
    dump_jsonl(args.out, rows)
    print(json.dumps({"rows": len(rows), "out": str(args.out),
                      "meetings": sorted({r["speaker_id"].rsplit("_", 1)[0] for r in rows})}))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
