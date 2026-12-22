# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = []
# ///
"""Run upstream's own auto_avsr loader against a converted tree.

    /path/to/venv/bin/python tools/vsr_data/check_upstream_loader.py \
        --upstream /Volumes/Sandisk/agents/avsr-upstream

This is the authoritative check: it uses upstream's ``datamodule/av_dataset.py``
(``AVDataset``), ``datamodule/data_module.py`` (``CustomBucketDataset`` and
``collate_pad``) and ``datamodule/transforms.py`` (``VideoTransform``) from
``mpc001/auto_avsr`` at ``182b62837773ab01052d4ac21ef1d2203ea7d267``, unmodified.

It needs torch, torchvision, torchaudio, pytorch-lightning and an upstream checkout, so it
does not run in the torch-free CI job. The stdlib emulation in ``proof_auto_avsr.py``
covers the same rules without torch; this script proves the emulation matches upstream.

The script builds the synthetic fixture, converts it and loads it. Nothing is downloaded
and nothing is trained.

Exit codes: 0 upstream loaded the tree as expected, 1 it did not.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import auto_avsr as aa
import proof_auto_avsr as proof


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--upstream",
        type=Path,
        default=Path("/Volumes/Sandisk/agents/avsr-upstream"),
        help="checkout of mpc001/auto_avsr at the pinned commit",
    )
    parser.add_argument("--subset", default="val", choices=["train", "val", "test"])
    parser.add_argument("--max-frames", type=int, default=aa.DEFAULT_MAX_FRAMES)
    parser.add_argument("--num-buckets", type=int, default=aa.DEFAULT_NUM_BUCKETS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if not (args.upstream / "datamodule" / "av_dataset.py").is_file():
        print(f"no auto_avsr checkout at {args.upstream}", file=sys.stderr)
        return 1
    if not shutil.which("ffmpeg"):
        print("ffmpeg is required to build the synthetic fixture", file=sys.stderr)
        return 1

    holder = None
    if args.out is None:
        holder = tempfile.TemporaryDirectory(prefix="comilla-upstream-loader-")
        work = Path(holder.name)
    else:
        work = args.out
        work.mkdir(parents=True, exist_ok=True)

    try:
        built = proof.build_export(work / "export", with_long_clip=False)
        report = aa.convert_export(work / "export", work / "auto_avsr_tree")
        if report.errors:
            print(json.dumps({"errors": report.errors}, indent=2), file=sys.stderr)
            return 1
        root = work / "auto_avsr_tree"
        label_file = aa.label_name(built["dataset"], "train")

        sys.path.insert(0, str(args.upstream))
        import torch  # noqa: E402  (upstream needs torch on the path)
        from datamodule.av_dataset import AVDataset  # noqa: E402
        from datamodule.data_module import CustomBucketDataset, collate_pad  # noqa: E402
        from datamodule.transforms import VideoTransform  # noqa: E402

        dataset = AVDataset(
            root_dir=str(root),
            label_path=str(root / "labels" / label_file),
            subset=args.subset,
            modality="video",
            audio_transform=None,
            video_transform=VideoTransform(args.subset),
        )
        buckets = CustomBucketDataset(
            dataset, dataset.input_lengths, args.max_frames, args.num_buckets
        )

        problems: list[str] = []
        batches: list[dict] = []
        for index in range(len(buckets)):
            collated = collate_pad(buckets[index])
            inputs = collated["inputs"]
            targets = collated["targets"]
            if inputs.dim() != 5:
                problems.append(f"inputs has {inputs.dim()} dimensions, expected 5")
            if tuple(inputs.shape[2:]) != (1, aa.LOAD_CROP_HW[0], aa.LOAD_CROP_HW[1]):
                problems.append(f"inputs are {tuple(inputs.shape)}, expected 88x88 crops")
            if tuple(targets.shape) != (inputs.shape[0], 1, targets.shape[-1]):
                problems.append(f"targets are {tuple(targets.shape)}, expected [B, 1, T]")
            if float(inputs.max()) > 3.6 or float(inputs.min()) < -2.6:
                problems.append("inputs fall outside the normalised range")
            batches.append(
                {
                    "size": int(inputs.shape[0]),
                    "input_shape": list(inputs.shape),
                    "target_shape": list(targets.shape),
                    "target_lengths": [int(value) for value in collated["target_lengths"]],
                }
            )

        print(
            json.dumps(
                {
                    "ok": not problems,
                    "upstream": str(args.upstream),
                    "subset": args.subset,
                    "clips": len(dataset),
                    "batches": batches,
                    "problems": problems,
                },
                indent=2,
            )
        )
        return 0 if not problems else 1
    finally:
        if holder is not None:
            holder.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
