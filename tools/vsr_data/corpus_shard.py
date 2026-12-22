# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow>=16", "huggingface_hub>=0.26"]
# ///
"""YouTube-Commons parquet shard -> fetcher JSONL rows.

    uv run tools/vsr_data/corpus_shard.py SHARD_ID [SHARD_ID ...] ROWS.jsonl
    uv run tools/vsr_data/corpus_shard.py --range 0-4 ROWS.jsonl

The corpus (`PleIAs/YouTube-Commons`, ~439 `cctube_N.parquet` shards of ~385 MB)
carries transcripts and provenance but no timestamps; `youtube_fetch.py` gets
timings from the caption track instead. This tool only reshapes rows: it keeps
the fields the fetcher and `candidate_filter.py` read and drops everything
else, so a few shards yield a manageable JSONL for ranking.

Rows keep `video_id`, `license`, `transcription_language`,
`original_language`, `channel_id`, `channel`, `title`, `text` and `word_count`.
Field names absent from a shard are passed through as empty; rows without a
usable `video_id` are skipped. Output is deterministic within a shard (parquet
row order) and shards are processed in the order given.

Requires `HF_TOKEN` in the environment only if the repo gates downloads;
YouTube-Commons is public, so the token is optional. Shards are cached under
`HF_HOME` (default `~/.cache/huggingface`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = "PleIAs/YouTube-Commons"
SHARD_TEMPLATE = "cctube_{n}.parquet"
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
BATCH_ROWS = 4096


def resolve_shards(specs: list[str], range_spec: str | None) -> list[int]:
    ids: list[int] = []
    for spec in specs:
        ids.append(int(spec))
    if range_spec:
        lo, hi = range_spec.split("-", 1)
        ids.extend(range(int(lo), int(hi) + 1))
    seen: set[int] = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shards", nargs="*", help="cctube shard numbers")
    parser.add_argument("--range", dest="range_spec", help="inclusive lo-hi")
    parser.add_argument("out", type=Path, help="output JSONL path")
    args = parser.parse_args()

    ids = resolve_shards(args.shards, args.range_spec)
    if not ids:
        parser.error("give shard numbers or --range")

    # Deferred imports: uv resolves the PEP 723 deps before this runs.
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w", encoding="utf-8") as out:
        for n in ids:
            path = hf_hub_download(
                REPO, SHARD_TEMPLATE.format(n=n), repo_type="dataset", token=token
            )
            pf = pq.ParquetFile(path)
            names = set(pf.schema_arrow.names)
            keep = [c for c in KEEP if c in names]
            if "video_id" not in names:
                print(f"shard {n}: no video_id column, skipped", file=sys.stderr)
                continue
            shard_rows = 0
            for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=keep):
                for rec in batch.to_pylist():
                    if not rec.get("video_id"):
                        continue
                    row = {k: rec.get(k) for k in KEEP}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    shard_rows += 1
            written += shard_rows
            print(f"shard {n}: {shard_rows} rows", file=sys.stderr)
    print(f"wrote {written} rows to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
