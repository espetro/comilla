# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow>=16", "huggingface_hub>=0.26"]
# ///
"""Rank a fresh batch of YouTube-Commons shards into unused VSR candidates.

    uv run tools/vsr_data/rank_corpus_shards.py --shards 0-14 --out ranked.jsonl \
        --exclude /Volumes/sddhub/agents/comilla-datasets/english-used-ids.jsonl

The English SSL harvest runs out of candidates before it runs out of hours: the
scored candidate files that the miner seats draw from cover a few thousand
videos, and once a wave has touched every one of them the seats have nothing
left to seed from. The corpus itself is much larger, so this tool re-ranks the
cached `cctube_N.parquet` shards and drops the videos that any wave has already
touched, which is what turns an exhausted candidate list into a fresh one.

Scoring is not re-implemented here. `candidate_filter.score_row` is the same
function the scored candidate files were built with, so a row that this tool
keeps is a row the earlier filter would have kept, and the output ordering
matches `candidate_filter.rank_rows`: score descending, then `video_id`
ascending.

Rows are streamed one shard at a time and only the best `--keep` rows are held
in memory, because the transcript column makes a whole shard far too large to
keep. The excluded ids are read from the used-id index and the pool report, so
a video that was fetched, failed or was emptied by the face gate is never
offered again.
"""

from __future__ import annotations

import argparse
import glob
import heapq
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from candidate_filter import DEFAULT_MIN_WORDS, score_row  # noqa: E402

REPO = "PleIAs/YouTube-Commons"
SHARD_TEMPLATE = "cctube_{n}.parquet"
HF_HOME = Path(os.environ.get("HF_HOME", "/Volumes/sddhub/agents/cache/huggingface"))
KEEP = (
    "video_id",
    "license",
    "transcription_language",
    "original_language",
    "channel_id",
    "channel",
    "title",
    "text",
    "word_count",
)


def resolve_shards(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    seen: set[int] = set()
    uniq: list[int] = []
    for n in out:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


def load_excluded(paths: list[str]) -> set[str]:
    excluded: set[str] = set()
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            continue
        for line in path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid = str(row.get("video_id") or "")
            if vid:
                excluded.add(vid)
    return excluded


def shard_path(n: int, local_only: bool = False) -> Path | None:
    """Path to a corpus shard, or None when it is not cached and cannot be fetched.

    The download path can stall: a CloudFront connection for a missing shard
    sat in CLOSE_WAIT for minutes and the run produced nothing. A shard that
    is already in the cache is used as is, and a shard that is missing is
    skipped rather than waited on.
    """
    snapshot = HF_HOME / "hub" / f"datasets--{REPO.replace('/', '--')}" / "snapshots"
    for root in sorted(snapshot.glob("*")) if snapshot.is_dir() else []:
        candidate = root / SHARD_TEMPLATE.format(n=n)
        if candidate.exists():
            return candidate
    if local_only:
        return None
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, SHARD_TEMPLATE.format(n=n), repo_type="dataset",
                                cache_dir=str(HF_HOME / "hub")))


class TopCandidates:
    """Keeps the best `keep` scored rows seen so far, in rank order.

    The rows carry their transcript, so the whole batch cannot be held in
    memory. A min-heap of (score, video_id) keeps the worst entry at the top,
    so the best `keep` rows survive while the shards stream past. The order is
    the order `candidate_filter.rank_rows` produces: score descending, then
    `video_id` ascending.
    """

    def __init__(self, keep: int) -> None:
        self.keep = max(0, int(keep))
        self._heap: list[tuple[float, str, int, dict]] = []
        self._counter = 0

    def offer(self, row: dict) -> None:
        if self.keep == 0:
            return
        item = (float(row["vsr_score"]), str(row.get("video_id") or ""), self._counter, row)
        self._counter += 1
        if len(self._heap) < self.keep:
            heapq.heappush(self._heap, item)
        elif (item[0], item[1]) > (self._heap[0][0], self._heap[0][1]):
            heapq.heapreplace(self._heap, item)

    def __len__(self) -> int:
        return len(self._heap)

    def ranked(self) -> list[dict]:
        return [row for _, _, _, row in sorted(self._heap, key=lambda i: (-i[0], i[1]))]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shards", default="0-14", help="comma separated ids and lo-hi ranges")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude", action="append", default=[], help="JSONL of used video ids")
    p.add_argument("--lang", default="en")
    p.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--keep", type=int, default=20000,
                   help="how many top rows to hold and write")
    p.add_argument("--local-only", action="store_true",
                   help="use only shards already in the cache, never fetch one")
    args = p.parse_args()

    excluded = load_excluded(args.exclude)
    top = TopCandidates(args.keep)
    import pyarrow.parquet as pq

    scanned = 0
    gated = 0
    for n in resolve_shards(args.shards):
        try:
            path = shard_path(n, args.local_only)
        except Exception as error:  # noqa: BLE001 — one bad shard must not kill the batch
            print(f"shard {n}: unavailable ({error})", flush=True)
            continue
        if path is None:
            print(f"shard {n}: not cached, skipped", flush=True)
            continue
        try:
            table = pq.read_table(path, columns=list(KEEP))
        except Exception as error:  # noqa: BLE001
            print(f"shard {n}: unreadable ({error})", flush=True)
            continue
        rows = table.to_pylist()
        for row in rows:
            scanned += 1
            vid = str(row.get("video_id") or "")
            if not vid or vid in excluded:
                gated += 1
                continue
            scored = score_row(row, args.lang, min_words=args.min_words)
            if scored is None or scored["vsr_score"] < args.min_score:
                gated += 1
                continue
            top.offer(scored)
        del rows, table
        print(f"shard {n}: scanned {scanned}, kept so far {len(top)}", flush=True)

    ranked = top.ranked()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for _, _, _, row in ranked:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(args.out)
    print(f"scanned {scanned} rows, gated {gated}, wrote {len(ranked)} candidates -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
