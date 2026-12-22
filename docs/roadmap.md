# Comilla roadmap: autonomous implementation plan

2026-12-23. Living plan for taking Comilla from macOS-only MLX app to a cross-platform, permissively-licensed product. Tracked on GitHub: milestones M0–M5 and issues in this repo (`espetro/comilla`). Companion contracts: `autonomy-policy.md`, `decisions.md`, `provenance-register.md`.

Priorities set by user: (1) cross-platform app, UI and inference; (2) model distillation/fine-tuning on permissively-licensed data, eventually a fully permissive architecture + dataset.

## Architecture direction (decided, see decisions.md)

- **Inference runtime: MLX on macOS, ONNX Runtime portable.** The Auto-AVSR encoder+CTC export is proven (fp32 775 MB, int8 `dyn-pw8-rn16` 203 MB, 100% argmax agreement vs PyTorch on the Comilla checkpoint). M1.4 quality passed; ORT encode stays ~2.7-3.6x slower than MLX (frontend/trunk convs), so MLX is the macOS shipping runtime and ONNX is the portable runtime for Windows/Linux behind the same `.gray` contract. ExecuTorch is the fallback if ORT hits a wall; a transcribe.cpp-style fork is last resort (user prefers llama.cpp/ONNX/ExecuTorch-class runtimes over a new lib).
- **Decoder: CTC beam in the client, optional server tier.** StormHacks proved greedy CTC on-device + beam+RNN-LM server-side. Comilla needs three decode tiers mapped onto that: draft reads (greedy CTC, latency-critical), final reads (beam), phrase mode (constrained decode). Whether the RNN-LM ships client-side (tiny ONNX export, unproven) or only server-side is an M1 spike.
- **UI: GPUI (native Rust + `gpui-kit`), not Tauri.** User preference recorded: Tauri's webview fragmentation is a deployment cost GPUI avoids with one renderer. Upstream GPUI has no tray/hotkey APIs; the proven pattern is `tray_icon` + `global-hotkey` crates (Cap, starlink-tray precedents). `remorses/gpuix` bindings are the fallback if native iteration is too slow — M2.0 is a time-boxed spike to settle it.
- **Capture: cross-platform face mesh replaces Apple Vision.** The 88x88@25fps mouth-crop contract is the invariant; the landmark extractor becomes a portable model (MediaPipe FaceLandmarker via ONNX, or equivalent) behind a trait. This is the largest single technical risk in M2.
- **Text insertion: platform trait.** macOS AX API port to Rust first (existing Swift `TextTarget` logic is the spec), then Windows UIA, Linux AT-SPI.
- **Licensing: two-track.** Track A keeps the current research-only checkpoints for the app (labelled non-commercial). Track B builds the permissive stack: permissive datasets + own-trained weights, targeting Apache-2.0 release. They share the ONNX runtime, UI and pipeline code.

## Milestones and tasks

GitHub issues carry the executable detail; this section is the map. Issue numbers are filled in as they are created.

### M0 — Scaffolding (this change)

- Agent guide, autonomy policy, decision log, provenance register seeded.
- ONNX spike artifacts preserved as decisions; proven stormhacks pipeline documented as reference (repo has no LICENSE — reference only, reimplement, do not vendor verbatim).
- Baseline UI spec: doop canvas `c_14e742cb7af30b23` (11 frames, `/tmp/comilla-ui/*.html` sources — copy into `docs/design/` when M2 starts).

### M1 — Runtime: production ONNX path

Goal: `lipread` (or successor binary) runs encoder+CTC+decode on ONNX Runtime on macOS arm64, matching MLX-path quality, behind a runtime flag. Unblocks every other platform.

- **M1.0 Port the proven ONNX pipeline into the repo.** Reimplement (do not copy — stormhacks is unlicensed) `export_onnx`/`convert_ckpt`/`quantize_onnx`/`regress_quantized` under `ops/onnx/`, adapted to this repo's checkpoint layout (`en.safetensors` + vocab). Inputs: the spike notes in decisions.md and `/tmp/avsr-spike/` artifacts while they last. Exit: `ops/onnx/README.md` + scripts that reproduce the 203 MB int8 artifact from `English.json` manifest weights.
- **M1.1 Decoder spike: RNN-LM export — DONE 2026-12-22** (verdict in `docs/decisions.md`, PR for issue #3). The attention decoder exports to ONNX (`ops/onnx/export_decoder.py`), composes with CTC beam scores in upstream beam search, and benchmarks client-side viable at beam≈8 fp32 (~21 ms/step; upstream beam=40 needs int8 first). The RNN-LM does not exist in the checkpoint or upstream, so beam+LM is moot until M3.6/M4 trains one; until then the LM tier stays server-side-only.
- **M1.2 CTC beam decoder in Rust (`ort` crate) — DONE 2026-12-22** (`crates/decode`, issue #4). `Beam.h` scoring ported verbatim; greedy + frame-paced beam + phrase `match()` over ONNX CTC log-probs, with a `decode` CLI bin for the eval harness. CTC-only by design: the attention decoder/RNN-LM stay server-side (M1.1), so this is the draft/final CTC tier, not the hybrid app decoder. Parity vs `Engine/Beam.h` via `beamref.cpp` on synthetic matrices; real-clip parity remains the M1.4 gate.
- **M1.3 Protocol + packaging — DONE 2026-12-22.** `lipread` pipe protocol v2 (`CMLP` + version, clean gate, spec in `docs/protocol.md`); Swift `Session` drains helper stderr into a 64 KiB ring; model manifest gains `runtime` + `quantization` (missing = mlx/fp32); ORT dylib bundling documented in `docs/ort-packaging.md` with `Scripts/bundle-ort.sh`. Mac shipping path stays MLX until M1.4.
- **M1.4 Parity gate — DONE 2026-12-22.** Quality passed (GRID `wer_delta` -0.0083, two-clip 0.0). macOS MLX encode budget 552/884/997 ms at T=37/73/151 (`ceil(mean × 1.5)`). MLX stays the macOS shipping runtime; ONNX is portable for Windows/Linux. Closeout in `docs/decisions.md`.

### M2 — Cross-platform shell (GPUI)

Goal: the full app surface runs on macOS via GPUI first (parity with current SwiftUI app), then Windows and Linux. Inference dependency: M1.

- **M2.0 Framework spike — DONE 2026-12-22: native GPUI + gpui-kit 1.1.0** (docs/research/2026-12-22-gpui-framework-spike.md, PR #30). gpuix rejected: standalone packaging broken on Bun 1.3.14, no tray/hotkey/HUD-level/darwin-x64, single-maintainer risk.
- **M2.1 macOS shell parity.** Dashboard (all phases), setup guide, HUD panel, menu-bar extra, Settings, Saved phrases — implemented against the doop baseline frames as the visual spec. `treshnanda-taste` skill applies to UI work. `app-rs` types words during dictation as they settle (`LiveWords`, ported 2026-12-22).
- **M2.2 Shell services.** `tray_icon` status item + menu, `global-hotkey` for push-to-talk (keep Carbon-equivalent UX: Ctrl/⌘P defaults, user-remappable — ties to B4 freely-configurable shortcut; Swift app stores `dictationShortcut` / `dictationShortcutSecondary`), HUD always-on-top panel.
- **M2.3 Capture pipeline port.** Camera (AVFoundation→cross-platform), face landmarks → 88x88@25fps mouth crops. Preserve preprocessing exactly (normalise 0.421/0.165, 12-frame smoothing, similarity warp — stormhacks spec §4 is the reference). Landmark model DECIDED (M3.3 audit): MediaPipe BlazeFace short-range + Face Mesh V2 via official `face_landmarker.task` → ONNX in ORT (Apache-2.0); keep Comilla's three-anchor definition, handle head-roll via previous-frame eye rotation. Openness START=0.043 / SUSTAIN=0.030 transfer to MediaPipe (GRID 8-clip spread ratio 1.031 vs Vision, 2026-12-22); no recalibration. Spike early with recorded-fixture parity tests vs the Vision path.
- **M2.4 Text insertion trait.** macOS: port `TextTarget` AX logic to Rust (secure-field refusal, caret verify, settle retries, web-editor CGEvent path). Windows: UIA. Linux: AT-SPI. Each platform module implements one trait; failures keep the pending-text pattern. **macOS crate: `crates/insert/`** (standalone `comilla-insert`; live TCC insert is still the coordinator gate).
- **M2.6 Backend wiring (macOS): code landed 2026-12-22.** `app-rs` drives `crates/capture`, `crates/decode` and `crates/insert`; checked offline with `comilla-app --transcribe`. Open: live camera and Accessibility run by a person, ONNX model download. Live insertion per utterance landed 2026-12-22. Camera preview (setup camera step, HUD, dashboard) landed 2026-12-22 on the capture path, headless-tested; a person still has to look at it on a real camera. Openness thresholds stay at the Vision values on MediaPipe (M2.3, 2026-12-22). Personalization profile → decode bonus (M4.3) is wired on this path: history JSONL and `profile.json` share the Swift Application Support folder; beam/hybrid take the permille vector; greedy and phrase match stay stock. Held words are editable before Insert and edits are recorded as corrections (M4.2, ported 2026-12-22). Dataset export is in the GPUI Settings sheet too (M4.4, ported 2026-12-22).
- **M2.5 Windows + Linux bring-up.** Engine crates compile on `windows-latest` and `ubuntu-latest`. `app-rs` on Windows now wires the real camera (nokhwa), ONNX decode and UIA inserter (`feat/app-rs-windows-backends`, 2026-12-22); unverified on hardware. `app-rs` on Linux wires the same camera over V4L2, ONNX decode and the AT-SPI inserter (`feat/app-rs-linux-backends`, 2026-12-22); CI builds it on Ubuntu, unverified on a desktop, not packaged. Signing and notarization equivalents stay user-gated (see autonomy-policy).

### M3 — Permissive model track

Goal: an eventually fully permissively-licensed VSR stack — architecture Apache-2.0 (auto_avsr code already is), weights trained on permissive data. Runs in parallel with M1/M2; mostly research + remote compute.

- **M3.1 Dataset license audit — DONE 2026-12-22.** No large permissive open-vocab VSR corpus exists for en/es (docs/research/2026-12-22-dataset-license-audit.md). Accepted: AMI, GRID, Lombard GRID, DeepLips (bootstrap-scale). Candidates: Pashto CC0, TalkingHead-1KH, HDTF, YouTube-Commons (needs-user ToS decision), ID-LR family. Consequence: Track B leans on user capture + synthetic retrain path; bootstrap corpora validate the pipeline only.
- **M3.2 Synthetic data pipeline — audit half DONE 2026-12-22.** No pretrained generator is usable (docs/research/2026-12-22-lipsync-generator-audit.md). Surviving path: self-owned identities + CC0 Common Voice/Kokoro audio + retrain MuseTalk/LatentSync/IP_LAP code on owned video — a GPU project, deferred behind M3.1. Real permissive corpora (M3.1) and the M4 flywheel are now the primary data hopes.
- **M3.3 Checkpoint provenance audit — DONE 2026-12-22.** No permissive VSR init or teacher exists; M3.6 is train-from-scratch on accepted data (auto_avsr Apache-2.0 code + MIT USR2.0/RAVEn/BRAVEn self-supervised recipe). Only open lead: undocumented-data Japanese AV-HuBERT (candidate, not planned around). Full tables: `docs/research/2026-12-22-checkpoint-provenance-audit.md`.
- **M3.4 Training pipeline.** Port auto_avsr `train.py` recipe to remote venues using the tiny-tts ops pattern (`ops/hf_jobs`, `ops/kaggle`): Kaggle batch is the free reference venue (account quota shared with tiny-tts, comilla cap 10 GPU h/week unless user revises), Colab supervised second, HF Jobs paid gated. Start with a measured pilot (steps/s, VRAM, crop throughput, kill-resume) before any real run. **M3.4a plumbing (2026-12-22):** `ops/` kernels + `ops/hf_jobs/submit.py` (prints commands, never submits) + `python -m training.pilot` CPU smoke. **M3.4a recipe (2026-12-22):** `ops/kaggle/vsr-train/kernel.py` now builds a real `train.py` argv (1 epoch, 1 T4, `max-frames` 400, `lr=0.0002`, from scratch) after the pilot. `train.py` has no tokenizer CLI; the kernel trains or installs our SentencePiece vocab over the hardcoded `unigram5000` filenames and refuses the LRS3 files that ship in the clone. Still not submitted; needs attached `joqsocjoq/comilla-vsr` built from accepted rows. Contract: `ops/kaggle/vsr-train/README.md`, `ops/training-pilot.md`. **M3.4b data contract (2026-12-22):** `tools/vsr_data/to_auto_avsr.py` converts a `tools/vsr_data` export bundle into the tree upstream's `train.py` reads (96x96 stored, 88x88 at read time, four-field label rows, 400-frame segment limit), proved against upstream's own loader in `tools/vsr_data/proof_auto_avsr.py` and `tools/vsr_data/check_upstream_loader.py`. Contract: `tools/vsr_data/README.md`.
- **M3.5 Permissive eval suite.** Fixed held-out set built only from accepted-provenance data (M3.1/M3.2 outputs + user-captured pairs). Research-only reference suites stay isolated and never gate shipping artifacts. `tools/vsr_data/dataset_manifest.py` generates the accepted-dataset manifest and fills `eval/suites/shipping-permissive-v1.json` from its speaker-held-out split; the suite stays `insufficient-data` until 50 eligible clips from 10 speakers exist, and the threshold stays a placeholder until a baseline is measured.
- **M3.6 First permissive checkpoint — strategy locked: scratch training.** No permissive init exists (M3.3); train smallest viable auto_avsr-architecture model on accepted data, optionally warm-started by MIT-licensed self-supervised pretraining (USR 2.0/RAVEn recipe) on our own accepted video. New token vocab from accepted text (current unigram5000 presumed research-corpus-built). Export through the M1 ONNX pipeline; WER/CER vs the research-only baseline documented honestly (it will be worse — expected and recorded). Data volume is the real constraint (auto_avsr zoo: 23h→93 WER vs 438h→36 WER).

### M4 — Self-improvement flywheel

Goal: opt-in local history + corrections + metrics feed both personalization (decode-time) and the M3 dataset pipeline.

- **M4.1 History store.** Opt-in SQLite/JSONL: `{id, ts, language, model_version, draft, final, corrections, destination_app, latency_ms}` — no video by default. Off by default, user-visible toggle, delete-all.
- **M4.2 Corrections capture — DONE 2026-12-22.** Review-phase edits write `History.Correction` (`from` original held words, `to` edited text) and insert the edited text. Metrics counters already landed in PR #26. CLI reference transcripts remain M5. AX cannot see post-insert edits.
- **M4.3 Personalization profile — DONE 2026-12-22 (Swift); app-rs port 2026-12-22.** Versioned local profile (names, jargon, saved phrases stats) feeding `Beam.h` shallow fusion / CTC beam bonuses. Reset deletes history, metrics and the profile (toggles stay). The GPUI shell writes the same `profile.json` / `history.jsonl` schema; learn-off is an empty bonus vector. app-rs records review-screen corrections too (2026-12-22).
- **M4.4 Dataset export — text bundle landed 2026-12-22; Settings button 2026-12-22.** `History.export` and `tools/vsr_data/export_history.py` write a versioned local bundle (`manifest.json`, `entries.jsonl`, `labels/train.csv`). Settings → History has **Export dataset…**, enabled while Record history is on: the user picks a local folder and Comilla writes a `Comilla Dataset` bundle inside it. Every row is `no_crops` and labelled `research-only`: history stores no video, and uncorrected text is output of a research-only model. The labels CSV is empty until crop pairs exist. Those pairs wait on a future opt-in video-capture feature (not in this milestone). Consent-first, local-only; the Swift API refuses when Record history is off. app-rs writes the same bundle from its own Settings button (2026-12-22).

### M5 — Server mode + agent-first CLI (deferred)

- Thin-client relay to a hosted `lipread` (Python auto_avsr or ONNX+decoder service), auth, per-device pairing. Enables the on-prem multi-device use case and removes client runtime concerns for CLI/agent use.
- `comilla` CLI: transcribe video file → text (single-speaker), batch mode, `--model`/`--lang` flags. Agent-first surface per user request; depends on M1 decode path being scriptable.

## Cross-cutting

- **Eval discipline** (tiny-tts rule, adopted): nothing grades itself. Every quality claim runs through a harness path with recorded artifacts; agents propose, harness scores, max 5 iterations per gate failure.
- **Compute venues**: Kaggle batch (free, 30 GPU h/wk account-wide shared with tiny-tts — comilla budget 10 h/wk default), Colab supervised via Lilo Default browser profile, HF Jobs paid gated. Credentials live in repo-root `.env`, never committed, never printed.
- **Queue discipline**: all background/delegated work enqueued via `coordinate` per `~/rules/delegation.md`; heavy compiles serialized.
- **UI spec**: doop canvas `c_14e742cb7af30b23` is the visual baseline; new explorations happen on that canvas, not in code first.

## Open decisions (need user input, non-blocking defaults taken)

1. gpuix vs native gpui+gpui-kit → M2.0 spike decides with criteria above; default native.
1. RNN-LM client-side vs server-only → DECIDED 2026-12-22 by M1.1: no RNN-LM weights exist in the auto_avsr checkpoint or upstream tree, so the LM tier stays server-side-only until M3.6/M4 trains one; the attention decoder itself is client-side-capable (verdict in `docs/decisions.md`).
1. Kaggle weekly GPU budget for comilla → default 10 h/wk, revisable.
1. Whether Track B (permissive) targets scratch training or permissive-init fine-tune → blocked on M3.3 audit.
1. Server mode timing → deferred until M1+M2 stable.
