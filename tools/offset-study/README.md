# Vision vs MediaPipe landmark offset study

Measures the offset between the two landmark paths that feed the same crop
geometry: Apple Vision on device (`Sources/Comilla/MouthTracker.swift`) and the
MediaPipe Face Landmarker ONNX path in `crates/capture` (roadmap M2.3, issue
#10). Training crops (`tools/vsr_data` in [comilla-vsr](https://github.com/espetro/comilla-vsr)) use MediaPipe landmarks; device crops
use Vision. This study sizes that difference before the first real training
run, as `docs/decisions.md` (2026-12-22 crops entry) requires.

## Reproduce

```bash
# clip: the NASA interview documented in crates/capture/README.md
ffmpeg -ss 150 -t 12 -i interview.mp4 -an -c:v libx264 -crf 16 clip.mp4

# MediaPipe side (crate)
cd crates/capture && ~/.forge/bin/forge build --release
./target/release/capture-landmarks clip.mp4 out/mediapipe

# Vision side (compiles the shipped MouthTracker.swift into the harness)
swiftc -O tools/offset-study/vision/main.swift Sources/Comilla/MouthTracker.swift -o .build/vision-study
.build/vision-study clip.mp4 out/vision

# analysis
uv run tools/offset-study/analyze.py out/mediapipe out/vision
# crop_diff.py imports the training crop geometry from a comilla-vsr checkout
# (../comilla-vsr by default, or COMILLA_VSR_DIR)
uv run tools/offset-study/crop_diff.py clip.mp4 out/mediapipe out/vision
```

Utterance-segmentation openness (GRID, speech vs silence from Sheffield `.align` files):

```bash
# ROOT holds one dir per clip, each with mediapipe/trace.csv and vision/crop_times.csv
uv run tools/offset-study/openness.py ROOT /path/to/grid/align/extracted
```

Needs `ffmpeg`/`ffprobe` on PATH, a Rust toolchain for the crate, and the macOS
SDK for Vision. The video is decoded once per side with the same commands
`crates/capture/src/video.rs` uses, so both landmark paths see identical
frames and timestamps.

## What each piece does

- `crates/capture/src/bin/capture-landmarks.rs` runs the crate's MediaPipe
  pipeline and dumps per-frame region centroids (eye rings, lip rings) and the
  three anchors, plus the usual 25 fps crops. Its `crops.gray` is byte-identical
  to `capture-fixture`'s on the same input.
- `vision/main.swift` decodes the video through the same ffmpeg PPM pipe,
  builds BGRA pixel buffers, and calls the real `MouthTracker.frame` for crops.
  Its `detect` mirrors `MouthTracker.detect` (same request, revision 3, same
  regions) only to dump landmarks, because the tracker does not expose them.
- `analyze.py` joins the two `landmarks.csv` files per frame, reports landmark
  and anchor deltas normalized by inter-ocular distance, resamples the Vision
  per-frame crops to 25 fps with the `resample.rs` rule, and diffs the final
  88x88 crops.
- `openness.py` compares the segmenter's six-frame spread (`sorted[4]-sorted[1]`)
  on speech vs silence frames from GRID alignments. 2026-12-22 on 8 clips:
  MediaPipe/Vision speech-median ratio 1.031, so START=0.043 and SUSTAIN=0.030
  stay.
- `crop_diff.py` reruns the `tools/vsr_data` geometry in Python on both anchor
  sets over the same decoded frames, isolating the landmark contribution to the
  crop difference from decoder and luma differences.

## Result on the NASA clip (2026-12-22)

360 frames at 30 fps, 211 with exactly one face on both paths (360/360
agreement on anchor presence). See the decisions.md entry for the verdict.

## Rerun on two more clips (2026-12-22)

The first-study caveat was one clip, one mostly-frontal face. Two more public
clips, same harness, same tolerances:

- `nasa2.mp4` — the same NASA interview (`jsc2021m000284`), a different 12 s
  cut at `-ss 280` (the first study used `-ss 150`), same 1280x720@30 source.
  360 frames, 236 with exactly one face on both paths (360/360 agreement).
- `grid-s4.mp4` — ten GRID sentences from speaker 4 concatenated
  (`ffmpeg -f concat` over `s4_*.mpg`, re-encoded to 25 fps), 360x288, 747
  frames, face on every frame on both paths (747/747 agreement). GRID is
  CC BY 4.0 (Cooke et al. 2006); same accepted row as the eval subset. The
  concatenation is a measurement convenience: sentences are independent
  utterances in identical framing, and landmark/crop stats do not depend on
  transcript continuity.

```bash
ffmpeg -ss 280 -t 12 -i interview.mp4 -an -c:v libx264 -crf 16 nasa2.mp4
for f in /path/to/mpg/s4_*.mpg; do echo "file '$f'"; done > grid-s4.txt
ffmpeg -f concat -safe 0 -i grid-s4.txt -an -c:v libx264 -crf 16 -r 25 grid-s4.mp4
# then the same four commands as above per clip
```

Results (Vision − MediaPipe, normalized by MediaPipe inter-ocular distance;
crop diff is end-to-end 88x88 gray levels):

| clip | frames w/ face | mouth \|delta\| mean/p95 | mouth signed bias | crop MAE mean/p95 |
|---|---|---|---|---|
| NASA t=150 (study 1) | 211 | 1.11% / 2.14% | +0.004%, +0.045% | 2.21 / 3.84 |
| nasa2 t=280 | 236 | 1.04% / 2.08% | −0.004%, −0.226% | 2.18 / 3.89 |
| grid-s4 | 747 | 2.13% / 3.75% | +0.98%, +1.61% | 2.56 / 4.18 |

Reading: the crop-level conclusion holds — end-to-end crop MAE stays ~2.2–2.6
gray levels on all three clips and `crop_diff.py` attributes essentially all
of it to the landmarks (port/decode noise 0.41–1.36). The proposed per-clip
tolerances were calibrated on one 1280x720 frontal clip and do not survive
low resolution: on 360x288 (median IOD ~47 px vs ~64 px) every region's
%IOD delta roughly doubles while the absolute pixel disagreement stays
~1 px, and the mouth anchor picks up a systematic ~0.9 px bias
(~1.9% IOD). That is still inside the ±4 px slack of the random 88x88 crop
augmentation training already applies, and the bias sign/magnitude varies
with source resolution, so no constant correction is fitted — same reasoning
as the first study.

The eval-harness recognition check ran 2026-12-22 on all 40 GRID clips
(`vsr-eval-grid` Vision crops vs `vsr-eval-grid-mediapipe` MediaPipe crops,
same references and backends): MediaPipe crops scored 5.8–7.5 WER points worse
on the MLX and ONNX backends, so "crops transfer" does not fully hold at
recognition level — see `docs/decisions.md` for the numbers and the options
this leaves before the first training run.

## Exporting eval-contract crops

`export_eval_crops.sh` turns a directory of source videos into `.gray` clips
in the eval contract (concatenated 88x88 uint8 frames at 25 fps) through the
MediaPipe path — the same `capture-landmarks` output the shipping app's crop
geometry uses:

```bash
# build the tool once
cd crates/capture && ~/.forge/bin/forge build --release

# one .gray per video, named after the video stem
tools/offset-study/export_eval_crops.sh /path/to/videos out/eval-clips
```

Used for the `vsr-eval-grid-mediapipe` eval suite: the 40 GRID `.mpg` clips
under `/Volumes/Sandisk/agents/tmp/comilla-grid/mpg/` were exported this way
and scored against the same references as `vsr-eval-grid` (whose clips are
the Vision/`MouthTracker` path). Per-clip landmarks and diagnostics stay in
the per-clip output dirs; only `crops.gray` enters the eval set.

## Crop-gap ablation (2026-12-22)

The recognition check found MediaPipe crops cost ~6–7.5 WER points on GRID.
To isolate the cause, `.gray` variants of the MediaPipe set were generated
with small Python transforms (frame drops, constant gray offset, integer-pixel
shifts) into `eval/datasets/ablate-mp-*/clips/`, each with an informational
`research-reference` suite `eval/suites/ablate-mp-*.json` scored by
`eval/run.py` with the ONNX backend only. Results (candidate WER, 240
reference units; baselines Vision 0.600 / MediaPipe 0.675):

| variant | WER | reading |
|---|---|---|
| trim2: 3 frame-mismatched clips to Vision length | 0.9444 | identical to untrimmed — timing dead |
| trim1: last frame dropped, all clips | 0.6708 | −0.4 pt, noise |
| bright: +2 gray levels | 0.6792 | slightly worse — photometric dead |
| shiftx: +1 px | 0.6708 | −0.4 pt, noise |
| shifty: +1 px | 0.7167 | +4.2 pt — vertical placement matters |
| shifty-up: −1 px | 0.6792 | +0.4 pt, noise |

Verdict: no cheap factor (tail frames, brightness, translation) explains the
gap; it is residual distributed landmark/warp noise. Full write-up in
`docs/decisions.md`. The variant datasets are gitignored like the parent
sets; regenerate them from `vsr-eval-grid-mediapipe/clips` with the same
transforms if needed.
