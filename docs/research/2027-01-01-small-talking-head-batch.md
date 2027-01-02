# Small talking-head batch at the 50 h freeze

Date: 2027-01-01. English hours plan carve-out: talking-head generator from 100 h pool, or earlier once GRID identities are ingested. GRID train speakers are in (`comilla-vsr-grid`, hold-outs s1/s2/s4/s29 stay out). This is the 50 h *data* action next to SSL-RAVEN, not a way to print 50 extra pool hours overnight.

## Size

Target **1.0 h** of accepted 96×96 gray crops with 16 kHz audio after the same face gate as real crops (90% one-face coverage). Floor 0.5 h, cap **2.0 h** for this batch.

At ~50 h real that is a mix of about 1:50 to 1:25 synth:real, well under the 8:1 training cap. Do not generate 8× real hours. Eval stays real (`vsr-youtube-test`, GRID hold-out speakers).

`hours-en.json` `synth_hours` counts only this manifest, keyed by crop sha256, `label_source: synthetic`.

## Identities

Still frames from GRID **training** speakers already in `comilla-vsr-grid` (s3, s5–s28, s30–s34 as they finish). Never s1, s2, s4, s29.

One still per speaker to start (first frame of an accepted crop). GRID is CC BY 4.0; keep the Cooke et al. 2006 attribution on every synth row.

Do not use YouTube-Commons faces. Do not use AMI closeups for this batch (license is fine, identity is messier, resolution is worse).

## Driving audio

Mozilla Common Voice English **validated** split, CC0. One utterance per clip, already transcribed.

Kokoro-82M (Apache-2.0 card) only if Common Voice English is too thin for 1 h of clips. Pin the `misaki` G2P path (espeak-ng fallback is GPL). Register the Kokoro row as accepted before use.

## Generator (pick one, then stop)

Confirm the **weight file** grant on Hugging Face (LICENSE or `license` tag on the files), then re-tag the provenance row. Code license is not enough.

Order:

1. **EchoMimic** (`BadToBest/EchoMimic`) if the checkpoint files are still Apache-2.0. Audio-driven, 512². Swap InsightFace if the stock pipeline loads it (MediaPipe `face_landmarker`, already accepted).
2. **LivePortrait** (HF MIT) only if EchoMimic fails to load. Video-driven; needs a separate audio-to-motion driver. InsightFace must be swapped before any clip is kept.
3. Skip **FantasyTalking + Wan2.1-I2V** for this batch (14B, undocumented video data, `candidate`).
4. Skip **LatentSync** published weights (OpenRAIL++ bars training on synthetic output). Skip **MuseTalk** published weights (HDTF contact). Retrain-later is a different job.

Do not run Hunyuan, OpenRAIL++, NC InsightFace, Wav2Lip LRS2 weights, or commercial lip-sync APIs.

## Fleet (probed 2027-01-01)

| Machine | What it actually is | Use | Do not |
| --- | --- | --- | --- |
| kinosmac (this laptop) | M4, 10 cores, 24 GiB, sddhub + KeVagiBe | Generator (MPS), SSL-RAVEN, hours recount, YouTube `yt-fetch` | Raise local `cpu-crop` to chase hours |
| kinosmac-pro | M1 MacBookPro17,1, 8 cores, **8 GiB**, ~59 GiB free on 228 GiB, ffmpeg + Python 3.12, Orca `ws://kinosmac-pro.tail876c20.ts.net:6800` (LAN 7 ms). sshd still refused. | Extra MediaPipe **crop** quota via `orca … --on kinosmac-pro` / `--environment kinosmac-pro`. 2 crop workers max on 8 GiB. | EchoMimic/Wan (8 GiB), dataset mirrors, CAS rsync, CUDA (there is none) |
| ovhcloud | 6× Haswell, 11 GiB RAM, 99 GiB disk ~57 GiB free | Queue pull, git, cheap CPU that is not MediaPipe | Crops, GRID mpg, sddhub copies, generator weights |

Orca already pairs all three (`host list`: local + environment `kinosmac-pro` + environment `vps`). That is the compute pool. A seat on pro does not count against this laptop's `cpu-crop=8`. It does not make EchoMimic fit on 8 GiB.

### Thin transfer (store small, ship small)

Measured kept crops on sddhub: GRID ~218 KiB gray mp4 + 93 KiB wav; SSL ~810 KiB + 354 KiB wav. One hour of accepted 96×96+16 kHz is about **0.4 GiB** either density. The 7.9 GiB GRID tree and YouTube sources stay here.

1. Pack a job as stills + CV wav (kilobytes) or already-cut sections, never full mpg/mkv.
2. Run `crop_video.py` on pro. Delete the 512² generator video (if any) and the inbound section as soon as the crop exists.
3. Pull back only `*.mp4` + `*.wav`/`*.flac` + one `manifest.jsonl` line. Hash here, ingest into `hours-en.json`.
4. No second copy of CAS on pro. No `rsync` of `comilla-vsr-grid`.

Talking-head generate stays on this M4 (24 GiB MPS). Pro only crops if we split still+wav → local generate → section to pro; for a 1 h batch that split is optional. Harvest overflow is the quota win: leftover GRID/AMI/SSL **sections** crop on pro while this machine keeps `yt-fetch` and recount.

## Pipeline

Work dir here: `/Volumes/KeVagiBe/agents/tmp/vsr-en-synth-b0` (unique bytes; do not `rsync` CAS trees onto KeVagiBe). On pro: `~/agents/tmp/vsr-en-crop-in` + `~/agents/tmp/vsr-en-crop-out` (internal disk, delete inbound after crop). Kept crops land under `/Volumes/sddhub/agents/comilla-datasets/comilla-vsr-synth-b0` once hashed.

Still + CV wav → generator **on M4** → 25 fps face video (ephemeral) → `crop_video.py` (M4 or pro) with the same 90% gate → append-only `manifest.jsonl`. New media AV1 (SVT q30) + FLAC if that encoder is in `crop_video.py` by then; otherwise the current lossless gray H.264 + PCM, and say so on the row.

Every row: `speaker_id`, `audio_id` (CV clip id), generator name, git commit, weights sha256, identity still sha256, crop sha256, wav/flac sha256, `label_source: synthetic`, GRID attribution, retrieval UTC.

Drops: append-only `skipped.jsonl` with a reason code. Never delete a row.

## Do not

- Mix synth into the 50 h SSL-RAVEN pilot until 20 clips pass a manual look and the face gate.
- Use GRID hold-out speakers as stills or as driving video.
- Raise `--min-free-gib` chase by writing synth onto `sddhub` while harvest is paused on disk.
- Add YouTube miners or a second unsharded GRID crop to "make room" for synth.
- Count generator wall time as pool hours. Only accepted crops count.

## Sequence at the 50 h freeze

1. Freeze harvest as the hours plan says; rewrite `hours-en.json`.
2. Register the chosen generator weights (file grant, hash).
3. Smoke 20 clips, one GRID train speaker, CV audio, MediaPipe face gate.
4. If smoke is clean, run the 1 h batch on this M4 (`mps:gpu`), then stop.
5. SSL-RAVEN on **real** audio-bearing crops as the 50 h training column.
6. Keep rest3 / leftover YouTube / IA / PeerTube on the real side toward 100 h. Overflow **crop** of leftover GRID/SSL sections goes to kinosmac-pro (2 workers), not the VPS.

Owner: English hours thread. Generate is `coordinate run --key mps:gpu` on kinosmac. Crop overflow is an Orca worker `--on kinosmac-pro` (`--repo vsr-en-crop-pro`, not `yt-fetch`).
