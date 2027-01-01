"""RAVEn-style audio-visual masked prediction on auto_avsr's encoders.

Written from the paper (Haliassos et al., arXiv 2212.06246), not from any
released training code: ahaliassos/raven and usr2 ship none, and the v1 ``usr``
repo that does has no license. The driver copies this file into the pinned
auto_avsr clone as ``ssl_runtime.py`` and patches ``train.py`` to import
``SSLModule``/``SSLDataModule`` in place of the supervised classes.

Each modality has a student and an EMA teacher of the same encoder. Teachers see
unmasked input, students see masked input, shallow predictors map student
outputs to teacher outputs:

    video student -> audio teacher (all frames)
    audio student -> video teacher (all frames)
    audio student -> audio teacher (masked frames only)

With ``target_norm="instance"`` (BRAVEn, arXiv 2404.02098) every teacher
channel is normalised over the clip's frames before the cosine loss. Without
it the targets share a large constant component and a predictor that ignores
its input already scores close to -3.

The video encoder keeps auto_avsr's module names, so the exported file loads
through ``train.py --pretrained-model-path F --transfer-encoder``.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from typing import Any

import torch
import torchvision
from cosine import WarmupCosineScheduler
from datamodule.av_dataset import load_audio, load_video
from datamodule.data_module import CustomBucketDataset
from espnet.nets.pytorch_backend.encoder.conformer_encoder import ConformerEncoder
from espnet.nets.pytorch_backend.frontend.resnet import video_resnet
from espnet.nets.pytorch_backend.frontend.resnet1d import audio_resnet
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask
from pytorch_lightning import LightningDataModule, LightningModule

CONFIG_ENV = "COMILLA_SSL_CONFIG"
EXPORT_NAME = "ssl_encoder.pth"
SAMPLES_PER_FRAME = 640  # 16 kHz audio / 25 fps video
DIM = 768


def ssl_config() -> dict:
    return json.loads(os.environ[CONFIG_ENV])


class Encoder(torch.nn.Module):
    """auto_avsr's frontend + projection + 12-block Conformer, without the heads."""

    def __init__(self, modality: str, blocks: int):
        super().__init__()
        self.frontend = video_resnet() if modality == "video" else audio_resnet()
        self.proj_encoder = torch.nn.Linear(512, DIM)
        self.encoder = ConformerEncoder(
            attention_dim=DIM, attention_heads=12, linear_units=3072,
            num_blocks=blocks, cnn_module_kernel=31,
        )

    def forward(self, x, padding_mask):
        x = self.proj_encoder(self.frontend(x))
        x, _ = self.encoder(x, padding_mask)
        return x


class Predictor(torch.nn.Module):
    """Shallow Transformer. Mask tokens enter here, never the encoders."""

    def __init__(self, dim: int, blocks: int):
        super().__init__()
        self.mask_token = torch.nn.Parameter(torch.zeros(DIM))
        torch.nn.init.normal_(self.mask_token, std=0.02)
        self.down = torch.nn.Linear(DIM, dim)
        self.blocks = ConformerEncoder(
            attention_dim=dim, attention_heads=8, linear_units=4 * dim,
            num_blocks=blocks, macaron_style=False, use_cnn_module=False,
        )
        self.up = torch.nn.Linear(dim, DIM)

    def forward(self, x, frame_mask, padding_mask):
        x = torch.where(frame_mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
        x, _ = self.blocks(self.down(x), padding_mask)
        return self.up(x)


def sample_mask(batch: int, frames: int, prob: float, length: int, device) -> torch.Tensor:
    """(B, T) bool. Every frame starts a masked span with ``prob``."""
    starts = torch.rand(batch, frames, device=device) < prob
    mask = starts.clone()
    for offset in range(1, length):
        mask[:, offset:] |= starts[:, :-offset]
    return mask


def cosine_loss(pred, target, weight) -> torch.Tensor:
    """Negative cosine similarity averaged over the frames selected by ``weight``."""
    sim = torch.nn.functional.cosine_similarity(pred.float(), target.float(), dim=-1)
    return -(sim * weight).sum() / weight.sum().clamp(min=1)


def normalize_targets(target, valid, mode: str) -> torch.Tensor:
    """(B, T, D) teacher outputs; "instance" = per channel over each clip's frames."""
    if mode == "none":
        return target
    target = target.float()
    weight = valid.unsqueeze(-1).to(target.dtype)
    count = weight.sum(1, keepdim=True).clamp(min=1)
    centered = target - (target * weight).sum(1, keepdim=True) / count
    var = (centered.square() * weight).sum(1, keepdim=True) / count
    return centered / (var.sqrt() + 1e-5)


def constant_bound(target, weight) -> torch.Tensor:
    """Lowest ``cosine_loss`` any predictor with one output per clip can reach."""
    unit = torch.nn.functional.normalize(target.float(), dim=-1)
    weight = weight.unsqueeze(-1).to(unit.dtype)
    norm = (unit * weight).sum(1).norm(dim=-1)
    return -norm.sum() / weight.sum().clamp(min=1)


def shuffle_gap(pred, target, weight) -> torch.Tensor:
    """How much better ``pred`` matches its own frame than a random frame of the clip."""
    perm = torch.stack([torch.randperm(target.shape[1], device=target.device)
                        for _ in range(target.shape[0])])
    shuffled = target.gather(1, perm.unsqueeze(-1).expand_as(target))
    kept = weight & weight.gather(1, perm)  # never score against padding
    return cosine_loss(pred, shuffled, kept) - cosine_loss(pred, target, kept)


def ema_momentum(step: int, total: int, base: float) -> float:
    """Cosine ramp from ``base`` to 1.0 over the run."""
    progress = min(step / max(total, 1), 1.0)
    return 1.0 - (1.0 - base) * (math.cos(math.pi * progress) + 1.0) / 2.0


class SSLModule(LightningModule):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.cfg = ssl_config()
        blocks = self.cfg["encoder_blocks"]
        self.video = Encoder("video", blocks)
        self.audio = Encoder("audio", blocks)
        self.video_teacher = self._teacher(self.video)
        self.audio_teacher = self._teacher(self.audio)
        dim, depth = self.cfg["predictor_dim"], self.cfg["predictor_blocks"]
        self.v_to_a = Predictor(dim, depth)
        self.a_to_v = Predictor(dim, depth)
        self.a_to_a = Predictor(dim, depth)
        self._step_end = None
        self._ema_step = 0

    @staticmethod
    def _teacher(student):
        return copy.deepcopy(student).requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # Teachers give deterministic targets (no dropout) but normalise with
        # batch statistics like the students do.
        for teacher in (self.video_teacher, self.audio_teacher):
            for module in teacher.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.eval()
        return self

    def training_step(self, batch, batch_idx):
        video, audio, lengths = batch["videos"], batch["audios"], batch["lengths"]
        batch_size, frames = video.shape[:2]
        valid = make_non_pad_mask(lengths.tolist()).to(video.device)
        padding = valid.unsqueeze(-2)
        prob, span = self.cfg["mask_prob"], self.cfg["mask_length"]
        video_mask = sample_mask(batch_size, frames, prob, span, video.device) & valid
        audio_mask = sample_mask(batch_size, frames, prob, span, video.device) & valid

        with torch.no_grad():
            video_target = self.video_teacher(video, padding)
            audio_target = self.audio_teacher(audio, padding)

        masked_video = video.masked_fill(video_mask[:, :, None, None, None], 0.0)
        masked_audio = audio.masked_fill(
            audio_mask.repeat_interleave(SAMPLES_PER_FRAME, dim=1).unsqueeze(-1), 0.0
        )
        video_out = self.video(masked_video, padding)
        audio_out = self.audio(masked_audio, padding)

        mode = self.cfg["target_norm"]
        # Collapse detector, on the raw teacher output so runs stay comparable
        # across target_norm: near 0 means one vector for every frame.
        with torch.no_grad():
            spread = torch.nn.functional.normalize(video_target[valid].float(), dim=-1).std(dim=0).mean()
            video_target = normalize_targets(video_target, valid, mode)
            audio_target = normalize_targets(audio_target, valid, mode)

        terms = {
            "v_to_a": (self.v_to_a(video_out, video_mask, padding), audio_target, valid),
            "a_to_v": (self.a_to_v(audio_out, audio_mask, padding), video_target, valid),
            "a_to_a": (self.a_to_a(audio_out, audio_mask, padding), audio_target, audio_mask),
        }
        losses = {name: cosine_loss(*term) for name, term in terms.items()}
        loss = sum(losses.values())
        with torch.no_grad():
            bound = sum(constant_bound(target, weight) for _, target, weight in terms.values())
            gap = sum(shuffle_gap(*term) for term in terms.values())

        for name, value in (("loss", loss), *((f"loss_{k}", v) for k, v in losses.items()),
                            ("teacher_spread", spread), ("constant_bound", bound),
                            ("loss_minus_bound", loss - bound), ("shuffle_gap", gap)):
            self.log(name, value, on_step=True, on_epoch=False, prog_bar=name == "loss",
                     batch_size=batch_size)
        self.log("batch_frames", float(lengths.sum()), on_step=True, on_epoch=False, batch_size=batch_size)
        self.log("batch_clips", float(batch_size), on_step=True, on_epoch=False, batch_size=batch_size)
        self.log("monitoring_step", torch.tensor(self.global_step, dtype=torch.float32))
        return loss

    def on_train_epoch_start(self):
        self._step_end = None

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # Once per optimizer step, not once per accumulated clip.
        if self.global_step != self._ema_step:
            self._ema_step = self.global_step
            self._update_teachers()
        if torch.backends.mps.is_available():
            self.log("mps_driver_gb", torch.mps.driver_allocated_memory() / 2**30,
                     on_step=True, on_epoch=False)
            # Clip lengths vary, so cached buffers pile up until the GPU runs
            # out of memory (seen at step 175 on a 24 GB M4).
            torch.mps.empty_cache()
        # End-to-end step time, data loading included. The first step of an
        # epoch has no predecessor and is not logged.
        now = time.perf_counter()
        if self._step_end is not None:
            self.log("step_seconds", now - self._step_end, on_step=True, on_epoch=False)
        self._step_end = now

    def _update_teachers(self):
        momentum = ema_momentum(
            self.global_step, int(self.trainer.estimated_stepping_batches), self.cfg["ema_momentum"]
        )
        with torch.no_grad():
            for student, teacher in ((self.video, self.video_teacher), (self.audio, self.audio_teacher)):
                for s, t in zip(student.parameters(), teacher.parameters()):
                    t.lerp_(s, 1.0 - momentum)
                for s, t in zip(student.buffers(), teacher.buffers()):
                    t.copy_(s)

    def on_train_end(self):
        if not self.trainer.is_global_zero or not self.args.exp_dir:
            return
        path = os.path.join(self.args.exp_dir, self.args.exp_name, EXPORT_NAME)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({k: v.cpu() for k, v in self.video.state_dict().items()}, path)
        print("SSL encoder init written to", path)

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.args.lr, betas=(0.9, 0.999),
                                      weight_decay=self.cfg["weight_decay"])
        batches = len(self.trainer.datamodule.train_dataloader()) / self.trainer.num_devices
        steps = math.ceil(batches / self.cfg["accumulate"])  # the scheduler steps with the optimizer
        scheduler = WarmupCosineScheduler(optimizer, self.args.warmup_epochs,
                                          self.args.max_epochs, steps)
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]


class PairDataset(torch.utils.data.Dataset):
    """Unlabeled video + same-stem 16 kHz FLAC/wav audio, in auto_avsr's label format."""

    def __init__(self, root_dir, label_path):
        with open(label_path) as handle:
            rows = [line.split(",") for line in handle.read().splitlines() if line]
        self.paths = [os.path.join(root_dir, row[0], row[1]) for row in rows]
        self.input_lengths = [int(row[2]) for row in rows]
        self.augment = torch.nn.Sequential(
            torchvision.transforms.RandomCrop(88),
            torchvision.transforms.RandomHorizontalFlip(0.5),
            torchvision.transforms.Grayscale(),
            torchvision.transforms.Normalize(0.421, 0.165),
        )

    def __getitem__(self, idx):
        video = self.augment(load_video(self.paths[idx]) / 255.0)
        audio = load_audio(self.paths[idx])
        samples = len(video) * SAMPLES_PER_FRAME
        audio = audio[:samples]
        audio = torch.nn.functional.pad(audio, (0, 0, 0, samples - len(audio)))
        audio = torch.nn.functional.layer_norm(audio, audio.shape, eps=1e-8)
        return {"video": video, "audio": audio}

    def __len__(self):
        return len(self.paths)


def collate(items):
    pad = torch.nn.utils.rnn.pad_sequence
    return {
        "videos": pad([i["video"] for i in items], batch_first=True),
        "audios": pad([i["audio"] for i in items], batch_first=True),
        "lengths": torch.tensor([len(i["video"]) for i in items]),
    }


class SSLDataModule(LightningDataModule):
    """Train split only: there is nothing to validate a pretext loss against."""

    def __init__(self, args: Any = None, train_num_buckets=50, num_workers=None):
        super().__init__()
        self.args: Any = args
        self.train_num_buckets = train_num_buckets
        self.num_workers = ssl_config()["num_workers"] if num_workers is None else num_workers

    def train_dataloader(self):
        dataset = PairDataset(
            self.args.root_dir, os.path.join(self.args.root_dir, "labels", self.args.train_file)
        )
        buckets = CustomBucketDataset(
            dataset, dataset.input_lengths, self.args.max_frames, self.train_num_buckets
        )
        return torch.utils.data.DataLoader(
            buckets, num_workers=self.num_workers, batch_size=None, shuffle=True,
            collate_fn=collate,
        )
