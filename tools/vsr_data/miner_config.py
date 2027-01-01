"""Device configuration for miner.py: one TOML file per machine. Stdlib only.

Everything that differs between machines lives here. What a pool row contains (crop
geometry, face gates, AV1+FLAC output) does not, and stays in the code.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

STAGES = ("acquire", "segment", "publish")
SCHEDULERS = ("coordinate", "none")


class ConfigError(ValueError):
    """The message names the offending key."""


@dataclass(frozen=True)
class Config:
    device: str
    pool_root: Path
    work_root: Path
    cache_root: Path
    model_cache: Path
    require_mounts: tuple[Path, ...]
    path_prepend: tuple[Path, ...]
    workers: dict[str, int]
    crop_workers: int
    min_free_gib: float
    max_videos: int
    max_minutes: float
    max_staged: int
    idle_exit_s: float
    max_fetch_failures: int
    scheduler: str
    slots: dict[str, str]
    # Where a second host's results travel. Validated and shown by `plan`; nothing copies yet.
    outbox: Path | None = None
    inbox: str | None = None


def _table(data: dict, name: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
    table = data.get(name, {})
    if not isinstance(table, dict):
        raise ConfigError(f"[{name}] must be a table")
    for key in required:
        if key not in table:
            raise ConfigError(f"missing {name}.{key}")
    unknown = sorted(set(table) - set(required) - set(optional))
    if unknown:
        raise ConfigError(f"unknown key {name}.{unknown[0]}")
    return table


def _text(value: object, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{key} must be a non-empty string")
    return value


def _path(value: object, key: str) -> Path:
    path = Path(os.path.expanduser(_text(value, key)))
    if not path.is_absolute():
        raise ConfigError(f"{key} must be absolute or start with ~")
    return Path(os.path.normpath(path))


def _paths(value: object, key: str) -> tuple[Path, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"{key} must be a list of paths")
    return tuple(_path(item, key) for item in value)


def _int(value: object, key: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ConfigError(f"{key} must be an integer of at least {minimum}")
    return value


def _number(value: object, key: str, minimum: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not value >= minimum:
        raise ConfigError(f"{key} must be a number of at least {minimum}")
    return float(value)


def parse(data: dict) -> Config:
    unknown = sorted(set(data) - {"device", "paths", "workers", "limits", "queue", "transfer"})
    if unknown:
        raise ConfigError(f"unknown table or key {unknown[0]}")
    device = _table(data, "device", ("name",), ("require_mounts", "path_prepend"))
    paths = _table(data, "paths", ("pool_root", "work_root", "cache_root", "model_cache"))
    workers = _table(data, "workers", STAGES, ("crop_workers",))
    limits = _table(data, "limits", ("min_free_gib", "max_videos", "max_minutes", "max_staged",
                                     "idle_exit_s"), ("max_fetch_failures",))
    queue = _table(data, "queue", ("scheduler",), tuple(f"{s}_slot" for s in STAGES))
    transfer = _table(data, "transfer", (), ("outbox", "inbox"))
    scheduler = queue["scheduler"]
    if scheduler not in SCHEDULERS:
        raise ConfigError(f"queue.scheduler must be one of {', '.join(SCHEDULERS)}")
    slots = {s: _text(queue[f"{s}_slot"], f"queue.{s}_slot") for s in STAGES if f"{s}_slot" in queue}
    if scheduler == "coordinate" and len(slots) != len(STAGES):
        raise ConfigError("the coordinate scheduler needs a queue slot for every stage")
    config = Config(
        device=_text(device["name"], "device.name"),
        pool_root=_path(paths["pool_root"], "paths.pool_root"),
        work_root=_path(paths["work_root"], "paths.work_root"),
        cache_root=_path(paths["cache_root"], "paths.cache_root"),
        model_cache=_path(paths["model_cache"], "paths.model_cache"),
        require_mounts=_paths(device.get("require_mounts", []), "device.require_mounts"),
        path_prepend=_paths(device.get("path_prepend", []), "device.path_prepend"),
        workers={s: _int(workers[s], f"workers.{s}", 1) for s in STAGES},
        crop_workers=_int(workers.get("crop_workers", 1), "workers.crop_workers", 1),
        min_free_gib=_number(limits["min_free_gib"], "limits.min_free_gib", 1),
        max_videos=_int(limits["max_videos"], "limits.max_videos", 0),
        max_minutes=_number(limits["max_minutes"], "limits.max_minutes", 0),
        max_staged=_int(limits["max_staged"], "limits.max_staged", 1),
        idle_exit_s=_number(limits["idle_exit_s"], "limits.idle_exit_s", 0),
        max_fetch_failures=_int(limits.get("max_fetch_failures", 5), "limits.max_fetch_failures", 1),
        scheduler=scheduler,
        slots=slots,
        outbox=_path(transfer["outbox"], "transfer.outbox") if "outbox" in transfer else None,
        inbox=_text(transfer["inbox"], "transfer.inbox") if "inbox" in transfer else None,
    )
    if config.crop_workers > 4:
        raise ConfigError("workers.crop_workers must be at most 4")
    # Work items are deleted after publishing, so the two trees must not contain each other.
    pool, work = config.pool_root, config.work_root
    if pool.is_relative_to(work) or work.is_relative_to(pool):
        raise ConfigError("paths.pool_root and paths.work_root must not contain each other")
    return config


def load(path: Path) -> Config:
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"{path}: {error}") from error
    return parse(data)
