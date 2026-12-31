# Agent guide: comilla

## Ground truth documents

Before changing direction, read the companion documents in `docs/`: `roadmap.md` (plan, milestones, tasks), `autonomy-policy.md` (what agents may do unsupervised), `decisions.md` (append-only decision log), `provenance-register.md` (license gate for any data, weights or teacher artifact). This repo implements them; it does not re-decide them. If a decision turns out wrong, record the evidence in `docs/decisions.md` and update the companion document in the same change.

## Commands

```bash
swift test
clang++ -std=c++20 -IEngine Tests/BeamTests.cpp -o .build/beam-tests && .build/beam-tests
clang++ -std=c++20 -IEngine Tests/ProtocolTests.cpp -o .build/protocol-tests && .build/protocol-tests
uv run --no-project --python 3.12 python -m unittest discover -s Tests -p 'test_*.py'
uv run tools/vsr_data/test_vsr_data.py   # training-data tools; needs ffmpeg
Scripts/typecheck.sh        # pyrefly gate for tools/vsr_data and ops/vsr_train
uv run --no-project --python 3.12 python eval/run.py list     # eval suites
uv run --no-project --python 3.12 python eval/run.py run --suite fixture-smoke --dry-run
python -m training.pilot --dry-run
python -m training.pilot --allow-cpu --synthetic-data --steps 8 --kill-resume-drill
python ops/hf_jobs/submit.py
Scripts/build.sh            # .build/Comilla.app (macOS only)
Scripts/dmg.sh              # local disk image

# Rust crates (crates/*, app-rs): use forge, not cargo
~/.forge/bin/forge build|test|check    # run inside the crate dir; store lives on /Volumes/Sandisk
```

UI verification for `app-rs` (GPUI): prefer `#[gpui::test]`/`VisualTestContext` headless tests and the app's own logs/state. OS-level GUI automation (screen capture, accessibility driving, synthetic clicks/keystrokes) is forbidden on this machine; tool-based UI flows through the app's own instrumentation are the sanctioned path.

See `CONTRIBUTING.md` for the full check list and `docs/evaluation.md` for recognition eval.

## Hard rules

1. **Nothing grades itself.** Recognition quality claims come only from the eval harness path (`docs/eval-plan.md`, harness in `eval/`). An agent may propose experiments and read results, but may not write scores it computed outside the harness. Score records are written only by the harness, through `eval/run.py`.
2. **Provenance before use.** Any corpus, pretrained checkpoint, teacher artifact or synthetic-data generator enters `docs/provenance-register.md` with its license reviewed before it touches training or shipping. `research-only` rows never enter a shipping or shipping-model training chain.
3. **Paid compute is gated.** HF Jobs and any paid venue: scripts print commands and cost ceilings; submission requires explicit user confirmation.
4. **The compiled artifact is the product.** Exercise `.build/Comilla.app` / the `lipread` binary, not just source-level tests, before claiming a platform feature works.
5. **License posture is binding.** Follow `~/rules/licensing.md`. Shipped code and weights target Apache-2.0/MIT. The grant on the **weight files** (MIT, Apache-2.0, BSD, ISC) is enough to use them for init, teachers, synthetic data, and shipping derivatives. Do not treat LRS2/VoxCeleb/HDTF-style training sets as infecting those weights (owner, 2026-12-31). CC-BY data we ingest ourselves is the tolerated mixed case with attribution. GPL/NC/SA, OpenRAIL++, and grants that bar training on outputs never enter a shipping or training chain. The current English/Spanish **auto_avsr** checkpoints remain research-only because their **weight grant** is research/NC (LRS2/LRS3/VoxCeleb2/AVSpeech), not because Apache-tagged siblings exist; label them in any distributed artifact.
6. **macOS remains the shipping platform until the roadmap says otherwise.** Cross-platform work lands behind flags; it does not destabilize the macOS app.
7. **Privacy invariant.** No video frames, audio or transcripts leave the device unless a user explicitly enables a feature that says so. History is opt-in, off by default, and never includes video.
8. **Heavy work goes through the queue.** Long training runs, large downloads and heavy compiles are `coordinate` jobs per `~/rules/delegation.md`, not ad-hoc foreground processes.
9. **Apple MPS is a shared resource.** Any job that touches the local GPU (training, probes, decode) runs under the `mps:gpu` lease so it serializes with the other projects on this machine instead of starving them: `coordinate run --key mps:gpu -- <cmd>`, or enqueue the job so it queues rather than blocks. The lease slot lives in `~/.config/coordinate/config.toml`. `ops/mps/probe.py` is the sanctioned entry point for MPS probes.
10. **Harvest lanes are separate.** YouTube fetch (`yt-fetch`, cap 2) is the rate-limited lane. GRID/AMI crop, ranking, and fingerprint jobs use `cpu-crop` and must not `--wait-on` a YouTube event. AMI HTTP uses `ami-http` (cap 1). Do not park English SSL behind GRID or AMI. Crop workers share an OUT_DIR only via `--shard I/N` and append-only `manifest.jsonl`. See `~/rules/harvest.md`.

## Milestone position

Integration branch: `develop` (all work lands there via PRs; `plan/autonomous-roadmap` is superseded). app-rs releases: tag `vX.Y.Z-YYYYMMDD-N` publishes a GitHub prerelease — see `docs/releasing-app-rs.md`.

Current: M1 complete (ONNX pipeline, Rust decode, parity gate, MLX-macOS/ONNX-portable split recorded). M2 code-complete on all three OSes: GPUI shell runs real capture/decode/insert backends on macOS (AVFoundation/AX), Windows (Media Foundation+MJPEG/UIA) and Linux (V4L2+MJPEG/AT-SPI); pending only real-hardware verification. M3 in progress: YouTube-Commons fetch pipeline accepted and bulk-fetching; Kaggle auto_avsr recipe real; dataset manifest + M3.5 suite generator landed; M3.6 scratch training waits on accumulated clips. M5 deferred.
