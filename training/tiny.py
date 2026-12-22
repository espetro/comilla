"""Stdlib stand-in model for the CPU smoke.

Measures plumbing (step loop, checkpoint, crop load), not recognition.
A handful of weights plus MSE on the crop mean. Seconds per run, no torch.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from training.crops import CropRecord, crop_mean, read_crop


@dataclass
class TinyConfig:
    width: int = 16
    lr: float = 1e-3


class TinyVSR:
    """Tiny linear stand-in. State is plain lists so pickle round-trips bit-identically."""

    name = "tiny"

    def __init__(self, config: TinyConfig, seed: int = 1234):
        self.config = config
        rng = random.Random(seed)
        self.weights = [rng.uniform(-0.1, 0.1) for _ in range(config.width)]
        self.bias = 0.0
        self.opt_m = [0.0] * config.width  # dummy momentum, stands in for optimizer
        self.scaler = None
        self._index = 0

    def state_dict(self) -> dict:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
            "opt_m": list(self.opt_m),
        }

    def load_state_dict(self, state: dict) -> None:
        self.weights = list(state["weights"])
        self.bias = float(state["bias"])
        self.opt_m = list(state["opt_m"])

    def position(self) -> dict:
        return {"index": self._index}

    def restore_position(self, position: dict) -> None:
        self._index = int(position["index"])

    def config_summary(self) -> dict:
        return {"backend": self.name, "width": self.config.width, "lr": self.config.lr}

    def step_on_crop(self, record: CropRecord) -> tuple[float, int]:
        _frames, _h, _w, payload = read_crop(record.path)
        mean = crop_mean(payload)
        target = (sum(record.token_ids) / max(len(record.token_ids), 1)) / 50.0
        pred = (sum(self.weights) / len(self.weights)) * mean + self.bias
        err = pred - target
        loss = err * err
        grad = 2.0 * err * mean / len(self.weights)
        lr = self.config.lr
        for i, weight in enumerate(self.weights):
            self.opt_m[i] = 0.9 * self.opt_m[i] + 0.1 * grad
            self.weights[i] = weight - lr * self.opt_m[i]
        self.bias -= lr * 2.0 * err
        self._index += 1
        return loss, 1

    def param_sha256(self) -> str:
        blob = repr((self.weights, self.bias, self.opt_m)).encode()
        return hashlib.sha256(blob).hexdigest()
