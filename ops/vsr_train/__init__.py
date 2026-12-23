"""Shared auto_avsr train driver: one TrainConfig renders patches and argv."""

from ops.vsr_train.driver import (
    AUTO_AVSR_PIN,
    Patch,
    TrainConfig,
    apply_patches,
    build_argv,
    build_patches,
    patch_names,
    probe_env,
    run,
    smoke_config,
)

__all__ = [
    "AUTO_AVSR_PIN",
    "Patch",
    "TrainConfig",
    "apply_patches",
    "build_argv",
    "build_patches",
    "patch_names",
    "probe_env",
    "run",
    "smoke_config",
]
