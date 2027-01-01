# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""The unlabeled SSL miner (ssl_pool.py) as stages, configured per machine.

    uv run tools/vsr_data/miner.py check   --config ops/miner/local.toml
    uv run tools/vsr_data/miner.py plan    --config ops/miner/local.toml sources.jsonl
    uv run tools/vsr_data/miner.py run     --config ... sources.jsonl [--shard 0/2]
    uv run tools/vsr_data/miner.py acquire --config ... sources.jsonl [--shard 0/1]
    uv run tools/vsr_data/miner.py segment --config ... [--shard 0/2]
    uv run tools/vsr_data/miner.py publish --config ... [--shard 0/1]

`run` takes one video through all three stages in one process. The stage commands do the
same through one directory per video under work_root, so each can have its own workers:
row.json (written last by acquire), spans.json (segment), and the directory is removed
once publish has recorded the video. Probing, cropping and pool writes are ssl_pool's.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crop_video as cv  # noqa: E402
import miner_config  # noqa: E402
import ssl_pool as sp  # noqa: E402
from miner_config import Config  # noqa: E402

PAUSE = 75  # EX_TEMPFAIL, as ssl_pool.mine: disk floor, download failures, stalled backlog
POLL_S = 5.0


class Pause(Exception):
    """Stop this process now and let it be queued again later."""


def prepare(config: Config) -> None:
    """Refuses a missing volume before anything is created under its mount point."""
    for mount in config.require_mounts:
        if not os.path.ismount(mount):
            raise Pause(f"volume not mounted: {mount}")
    for root in (config.pool_root, config.work_root, config.cache_root):
        root.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = str(config.cache_root)  # yt-dlp
    os.environ["HF_HOME"] = str(config.cache_root / "huggingface")
    if config.path_prepend:
        os.environ["PATH"] = os.pathsep.join([*map(str, config.path_prepend), os.environ["PATH"]])


def check_space(config: Config) -> None:
    for root in (config.pool_root, config.work_root):
        if sp.free_gib(root) < config.min_free_gib:
            raise Pause(f"disk pause: under {config.min_free_gib} GiB free at {root}")


def done_ids(config: Config) -> set[str]:
    """Videos not to start again: succeeded, or terminally unavailable at the source."""
    with sp.locked(config.pool_root):
        latest = {}
        for report in sp.jsonl(config.pool_root / sp.REPORT):
            latest[report["video_id"]] = report
    return {video for video, report in latest.items()
            if report["status"] == "done" or report.get("fetch") == "unavailable"}


def mine_shard(video_id: str, shard: tuple[int, int]) -> bool:
    return cv.clip_shard(video_id, shard[1]) == shard[0]


def pending(sources: Path, register: Path, config: Config, shard: tuple[int, int]) -> list[dict]:
    """Source rows this worker still has to mine, after the register and licence gates."""
    statuses, seen = sp.corpus_statuses(register), done_ids(config)
    rows = []
    for row in sp.jsonl(sources):
        reason = sp.usable(row, statuses)
        # The id names a directory that publish deletes.
        if not reason and row["video_id"].startswith("."):
            reason = "unsafe id"
        if reason:
            print(f"skip {row.get('video_id')}: {reason}", file=sys.stderr)
        elif row["video_id"] not in seen and mine_shard(row["video_id"], shard):
            seen.add(row["video_id"])
            rows.append(row)
    return rows


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    cv.atomic_jsonl(path, [value])  # one object, never seen half written


def acquire_result(row: dict, sources: Path, item: Path) -> tuple[bool, str | None, str]:
    """Acquire one video and classify a remote failure. False means there is no video."""
    shutil.rmtree(item, ignore_errors=True)  # a half-finished attempt
    item.mkdir(parents=True)
    local = row.get("video_path")
    if local:
        source = (sources.parent / local).resolve()
        fetched = sp.FetchResult(source)
    else:
        time.sleep(random.uniform(*sp.yf.DEFAULT_SLEEP))
        fetched = sp.download_result(row["video_id"], item)
        source = fetched.source
    if source is None or not source.is_file():
        return False, fetched.kind, fetched.error
    write_json(item / "row.json", {**row, "source": str(source)})
    return True, None, ""


def acquire(row: dict, sources: Path, item: Path) -> bool:
    """Source acquisition: puts one video into `item`, or names the local file. False: no video."""
    return acquire_result(row, sources, item)[0]


def segment(item: Path, landmarks) -> None:
    """Probe/segment: writes the spans of continuous face presence."""
    source = Path(read_json(item / "row.json")["source"])
    try:
        result = {"spans": sp.segments(sp.probe_video(source, landmarks))}
    except (cv.Skip, subprocess.CalledProcessError) as error:
        result = {"error": str(error)[:200]}
    write_json(item / "spans.json", result)


def publish(item: Path, config: Config, register: Path, landmarks, executor=None) -> dict:
    """Crop/publish: canonical crops and audio into the pool, then drops the work item."""
    row, probed = read_json(item / "row.json"), read_json(item / "spans.json")
    report = {"video_id": row["video_id"], "status": "failed"}
    if row["video_id"] in done_ids(config):
        # Killed after recording, or another miner on this pool got there first. A second
        # report would count the video's hours twice.
        shutil.rmtree(item, ignore_errors=True)
        return {**report, "status": "done"}
    new: list[dict] = []
    refused = sp.usable(row, sp.corpus_statuses(register))  # may have changed since acquire
    if refused or "error" in probed:
        report["reason"] = refused or probed["error"]
    else:
        try:
            new, report = sp.mine_video(row, Path(row["source"]), config.pool_root, landmarks,
                                        spans=[(a, b) for a, b in probed["spans"]],
                                        executor=executor)
        except (cv.Skip, subprocess.CalledProcessError) as error:
            report["reason"] = str(error)[:200]
    finish(config, item, new, report)
    return report


def finish(config: Config, item: Path, new: list[dict], report: dict) -> None:
    sp.record(config.pool_root, new, report)
    sp.log_drop(config.work_root, report, new)
    print(json.dumps(report), file=sys.stderr, flush=True)
    shutil.rmtree(item, ignore_errors=True)  # a local source is outside it and stays


def load_landmarks(config: Config):
    return cv.Landmarks(cv.model_path(config.model_cache))


class Failures:
    """Botcheck/transient downloads in a row that give nothing usually mean a rate limit."""

    def __init__(self, limit: int = 5):
        self.row = 0
        self.limit = limit

    def count(self, ok: bool, kind: str | None = None) -> None:
        lane_failure = not ok and kind != "unavailable"
        self.row = 0 if ok else self.row + int(lane_failure)
        if self.row >= self.limit:
            raise Pause(f"{self.limit} downloads failed in a row (rate limit?)")


@contextlib.contextmanager
def crop_executor(config: Config):
    """One crop worker pool per miner process when nested cropping is configured."""
    if config.crop_workers <= 1:
        yield None
        return
    signal.signal(signal.SIGINT, sp._interrupt_once)
    with sp.crop_pool(config.crop_workers, cv.model_path(config.model_cache)) as executor:
        yield executor


def run(config: Config, sources: Path, register: Path, shard: tuple[int, int], landmarks) -> None:
    failures, started = Failures(config.max_fetch_failures), time.monotonic()
    with crop_executor(config) as executor:
        for attempted, row in enumerate(pending(sources, register, config, shard)):
            if sp.mine_budget_hit(attempted, config.max_videos, started, config.max_minutes):
                return
            check_space(config)
            item = config.work_root / "run" / row["video_id"]
            ok, kind, error = acquire_result(row, sources, item)
            if ok:
                segment(item, landmarks)
                publish(item, config, register, landmarks, executor=executor)
            else:
                report = {"video_id": row["video_id"], "status": "failed"}
                if kind:
                    report["fetch"] = kind
                    report["reason"] = f"fetch {kind}: {error}"[:200]
                finish(config, item, [], report)
            failures.count(ok, kind)


def acquire_stage(config: Config, sources: Path, register: Path, shard: tuple[int, int]) -> None:
    staged = config.work_root / "staged"
    failures, started, attempted = Failures(config.max_fetch_failures), time.monotonic(), 0
    for row in pending(sources, register, config, shard):
        item = staged / row["video_id"]
        if (item / "row.json").is_file():
            continue
        if sp.mine_budget_hit(attempted, config.max_videos, started, config.max_minutes):
            return
        waited = time.monotonic()
        while len(list(staged.glob("*/row.json"))) >= config.max_staged:
            if time.monotonic() - waited >= config.idle_exit_s:
                raise Pause(f"backlog of {config.max_staged} videos is not draining")
            time.sleep(POLL_S)
        check_space(config)
        attempted += 1
        ok, kind, error = acquire_result(row, sources, item)
        if not ok:
            report = {"video_id": row["video_id"], "status": "failed"}
            if kind:
                report["fetch"] = kind
                report["reason"] = f"fetch {kind}: {error}"[:200]
            finish(config, item, [], report)
        failures.count(ok, kind)


def ready(config: Config, stage: str, shard: tuple[int, int]) -> list[Path]:
    staged = config.work_root / "staged"
    needs = "row.json" if stage == "segment" else "spans.json"
    items = (path.parent for path in sorted(staged.glob(f"*/{needs}")))
    return [item for item in items if mine_shard(item.name, shard)
            and not (stage == "segment" and (item / "spans.json").is_file())]


def consume(config: Config, stage: str, register: Path, shard: tuple[int, int], landmarks, executor=None) -> None:
    """segment or publish: works through ready items, exits after idle_exit_s with none."""
    idle_since = time.monotonic()
    while True:
        items = ready(config, stage, shard)
        for item in items:
            if stage == "segment":
                segment(item, landmarks)
            else:
                check_space(config)
                publish(item, config, register, landmarks, executor=executor)
        if items:
            idle_since = time.monotonic()
        elif time.monotonic() - idle_since >= config.idle_exit_s:
            return
        else:
            time.sleep(POLL_S)


def plan(config: Config, path: Path, sources: Path, staged: bool) -> list[str]:
    """The commands that start this device's workers. Printed, never executed."""
    if config.scheduler == "coordinate":  # the job's cwd is the repo, not the caller's
        path, sources = path.resolve(), sources.resolve()
    lines = []
    for stage in (miner_config.STAGES if staged else ("run",)):
        # `run` fetches and crops in one process, so the fetch worker count and slot bound it.
        slot_stage = "acquire" if stage == "run" else stage
        count = config.workers[slot_stage]
        for index in range(count):
            command = ["uv", "run", "tools/vsr_data/miner.py", stage, "--config", str(path)]
            if stage in ("run", "acquire"):
                command.append(str(sources))
            command += ["--shard", f"{index}/{count}"]
            if config.scheduler == "coordinate":
                if config.path_prepend:  # `uv` itself must be found, before prepare() runs
                    search = [*map(str, config.path_prepend), os.environ["PATH"]]
                    command = ["/usr/bin/env", f"PATH={os.pathsep.join(search)}", *command]
                limit = f"{int(config.max_minutes) + 120}m" if config.max_minutes else "0"
                command = ["coordinate", "enqueue", "--cwd", str(sp.cv.REPO),
                           "--repo", f"miner-{config.device}-{stage}-{index}",
                           "--slot", config.slots[slot_stage], "--lane", "batch",
                           "--max-runtime", limit, "--", *command]
            lines.append(shlex.join(command))
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "plan", "run", *miner_config.STAGES):
        p = commands.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        if name in ("plan", "run", "acquire"):
            p.add_argument("sources", type=Path, help="JSONL, as for ssl_pool.py mine")
        if name == "plan":
            p.add_argument("--staged", action="store_true", help="one job per stage worker")
        if name in ("run", *miner_config.STAGES):
            p.add_argument("--shard", type=sp.shard, default=(0, 1))
            p.add_argument("--register", type=Path, default=sp.REGISTER)
    args = parser.parse_args(argv)
    try:
        config = miner_config.load(args.config)
    except miner_config.ConfigError as error:
        print(f"config error: {error}", file=sys.stderr)
        return 2
    if args.command == "check":
        print(json.dumps(vars(config), default=str, indent=2))
        return 0
    if args.command == "plan":
        print("\n".join(plan(config, args.config, args.sources, args.staged)))
        return 0
    try:
        prepare(config)
        if args.command == "acquire":
            acquire_stage(config, args.sources, args.register, args.shard)
        elif args.command == "run":
            run(config, args.sources, args.register, args.shard, load_landmarks(config))
        elif args.command == "publish":
            with crop_executor(config) as executor:
                consume(config, args.command, args.register, args.shard, load_landmarks(config),
                        executor=executor)
        else:
            landmarks = load_landmarks(config)
            consume(config, args.command, args.register, args.shard, landmarks)
    except Pause as reason:
        print(reason, file=sys.stderr)
        return PAUSE
    return 0


if __name__ == "__main__":
    sys.exit(main())
