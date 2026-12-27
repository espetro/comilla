# comilla-capture

Camera or video frames to 88x88 grayscale mouth crops at 25 fps, with MediaPipe landmarks in ONNX Runtime in place of Apple Vision (roadmap M2.3, issue #10). The Vision-vs-MediaPipe landmark offset was measured on the NASA clip below (`tools/offset-study/`, verdict in `docs/decisions.md` 2026-12-22): the mouth anchor is unbiased and end-to-end crops differ by 2.2 gray levels mean.

## Pipeline

```text
camera (AVFoundation on macOS, nokhwa/Media Foundation or V4L2 elsewhere, about 720p)   or   video file (ffmpeg)
  |
  v
BlazeFace short range, 128x128 letterbox      every frame; more than one face means no face
  |
  v
Face Mesh V2, 256x256 rotated crop            roll and box from the previous frame's landmarks,
  |                                           from the detector when acquiring
  v
eye rings and lip rings                       3 anchors: image-left eye, image-right eye, mouth
  |
  v
0.24 s trailing smoothing, similarity warp to the mean face, 88x88 bilinear luma, openness
  |
  v
25 fps resampling (nearest frame)             MouthFrame { gray, openness, timestamp } + FaceState
```

The API is `CaptureSource` (a stream of `Update { state, frames, .. }`), implemented by `Pipeline<S: FrameSource>`. `camera::Camera` and `video::VideoFile` are the two frame sources. On macOS the camera is AVFoundation; on Windows and Linux it is [`nokhwa`](https://crates.io/crates/nokhwa) 0.10.11 (Media Foundation / V4L2) behind the same `camera::Camera` name, with the same contract: closest-to-720p format, unmirrored RGB frames, a bounded channel that drops late frames, clean shutdown on drop. `nokhwa` is the only camera dependency and only builds on those targets; its default `decoding` feature stays off because it decodes MJPEG through `mozjpeg-sys`, a C dependency we cannot verify cross-compiling. MJPEG cameras are supported anyway: `src/mjpeg.rs` decodes the compressed payload with `zune-jpeg` 0.5 (pure Rust, MIT/Apache-2.0), the only unconditional new dependency, kept platform-neutral so its decode path is unit-tested on macOS. `FaceState` is `None`, `Detected` or `TrackingLost` (no face, but one was seen less than 0.5 s ago). Mean 0.421 / std 0.165 normalisation is not applied here; it stays with the model runner, as in `Engine/Model.cpp`.

## Use

```bash
cargo test --release                                   # needs ffmpeg and ffprobe on PATH
cargo run --release --bin capture-fixture -- clip.mp4 out/
cargo run --release --bin capture-camera -- --status   # access and device, camera stays off
cargo run --release --bin capture-camera -- 10         # turns the camera on for 10 s
```

`capture-fixture` writes `crops.gray` (raw 88x88 frames), `trace.csv` (25 fps openness) and `anchors.csv` (per input frame, source pixels). To look at the crops: `ffmpeg -f rawvideo -pix_fmt gray -s 88x88 -r 25 -i out/crops.gray crops.mp4`.

The `ort` crate downloads a prebuilt ONNX Runtime from its maintainer (pyke) at build time and links it into the binary. ONNX Runtime telemetry is switched off. Only the CPU provider is used.

## Models and provenance

See the "MediaPipe BlazeFace short range + Face Mesh V2" row in the [provenance register](https://github.com/espetro/comilla-vsr/blob/main/docs/provenance-register.md) (accepted, Apache-2.0) and Table 2 of the [checkpoint audit](https://github.com/espetro/comilla-vsr/blob/main/docs/research/2026-12-22-checkpoint-provenance-audit.md).

Source: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`, retrieved 2026-12-22.

| File | SHA-256 |
|---|---|
| `face_landmarker.task` | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `face_detector.tflite` | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` |
| `face_landmarks_detector.tflite` | `c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5` |
| `models/face_detector.onnx` | `d22cc3db85502e116aaea68e1f208079f564768873e33e8c04f545bcc3b36a28` |
| `models/face_landmarks_detector.onnx` | `4a6bb2d20345c2a80d827d723ef1b7029dfc2ee152a479b7f86d58dccbad016a` |

The ONNX files are committed (5.3 MB), embedded in the binary and hash-checked at load. tf2onnx does not produce the same bytes twice, so `scripts/convert_models.sh` checks a new conversion against TFLite numerically (tolerance 1e-3) and the pins then have to be updated by hand.

`https://storage.googleapis.com/mediapipe-assets/face_landmarker.task` also resolves but is an older bundle with a smaller landmark model and no blendshapes. It is not what this crate uses.

## Evidence so far (2026-12-22)

Official MediaPipe FaceLandmarker (Python, same `.task`) against this crate's anchors, on 12 s of the NASA video below (360 frames at 30 fps, 211 with a face, 149 showing a title card). This checks the ONNX wiring, not parity with Apple Vision.

| | mean | p95 | max |
|---|---|---|---|
| image-left eye, % of inter-ocular distance | 0.84 | 1.64 | 3.99 |
| image-right eye | 1.82 | 3.46 | 4.81 |
| mouth | 0.96 | 1.98 | 2.59 |

Face presence agreed on all 360 frames. The signed mean offset was at most 0.11 source pixels on any anchor.

To reproduce: download [the video](https://images.nasa.gov/details/jsc2021m000284_NASA_Astronaut_Candidate_Marcos_Berrios%20-%20Spanish%20Language) (medium size), cut it with `ffmpeg -ss 150 -t 12 -i interview.mp4 -an -c:v libx264 -crf 16 clip.mp4`, run `capture-fixture`, then `scripts/reference_mediapipe.py` (usage in its header).

## Fixtures

`tests/fixtures/face.png` is a 320x320 crop of NASA photo [S99-00858](https://images.nasa.gov/details/S99-00858), the official STS-93 portrait of Eileen Collins. NASA still images are generally not subject to copyright in the United States ([media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)); their use here implies no endorsement. It is test data only, never training data. The video above is not committed.

## Parity checklist against `MouthTracker.swift`

Ported and covered by tests:

- [x] Mean-face reference points, 0.24 s trailing window, 0.5 s gap reset, reset on lost face
- [x] Smoothed shape moved onto the current frame's position
- [x] Least-squares similarity without reflection
- [x] Eye order decided by the mouth position; faces with the mouth outside the image or eyes under 1 px apart are dropped
- [x] 88x88 bilinear sampling with pixel centres at +0.5, black outside the frame
- [x] Openness: inner lip height over outer lip width, after the transform
- [x] Exactly one face, else nothing
- [x] 720p, full-range 4:2:0 luma, unmirrored, rotation 0, late frames dropped
- [x] 25 fps nearest-frame resampling, as in `Recording.append` (gap limit 0.32 s)

Known differences:

- Landmarks are MediaPipe's, not Vision's. The mouth anchor averages 20 outer and 20 inner points, so both rings weigh the same; Vision's regions have different point counts.
- Resampling happens inside the crate and frames carry the 25 fps slot time, not the camera time.
- On macOS the camera accepts only `420f`. Swift also falls back to `420v` and BGRA. On Windows and Linux the nokhwa source takes the closest decodable format to 1280x720 (uncompressed YUYV/NV12/RGB, or MJPEG decoded via zune-jpeg; `GRAY` excluded). Format ties go to higher fps, then uncompressed over MJPEG.
- Video files are decoded to RGB and converted with the cv2 gray weights, so their luma is not the camera's Y plane.

Still to do:

- [ ] Run `capture-camera` on real webcams. The macOS, Windows and Linux camera code compiles (`cargo check --target x86_64-pc-windows-msvc` green; Linux check is blocked locally by `v4l2-sys-mit` needing kernel headers, CI covers it) but no non-macOS path has run on hardware: real format lists, permission prompts, MJPEG decode throughput at 30 fps and MF/v4l2 quirks are unverified.
- [x] Compare crops and anchors against the Swift path on one public clip — done in `tools/offset-study/` on the NASA video above; landmark offset is small (decisions.md 2026-12-22). Repeat on 1-2 more clips before the first real training run.
- [x] Recalibrate the openness thresholds in `Recording` (0.043 to start motion, 0.030 to sustain it). Measured on 8 GRID clips (2026-12-22, `tools/offset-study/openness.py`): the six-frame spread matches Vision (speech median ratio 1.031), so the Vision-tuned constants stay.
- [ ] Check recognition output on both sets of crops through the eval harness.
- [x] Windows and Linux camera sources via nokhwa (see the dependency note above). `app-rs` wiring to consume them is a separate change.
