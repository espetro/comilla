# Vision vs MediaPipe landmark offset study

Measures the offset between the two landmark paths that feed the same crop
geometry: Apple Vision on device (`Sources/Comilla/MouthTracker.swift`) and the
MediaPipe Face Landmarker ONNX path in `crates/capture` (roadmap M2.3, issue
#10). Training crops (`tools/vsr_data`) use MediaPipe landmarks; device crops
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
