# app-rs preview frame rate

Issue #8. Measured 2026-12-22 on a MacBook Air (4 performance and 6 efficiency cores), release build, lid closed, so the camera delivered no frames. Load average was between 14 and 80 during the runs, so treat the times as upper bounds with wide spread.

## Where a frame's time goes

`forge test --release stage_times -- --ignored --nocapture` in `crates/capture` runs the `Processor` on the portrait fixture, posed on a 569x320 canvas, for 120 frames after warm-up. One run at load 45 to 80:

| Stage | p50 ms | p95 ms |
| --- | --- | --- |
| total | 49.30 | 81.60 |
| face detector (BlazeFace, every frame) | 7.28 | 14.54 |
| face mesh input sampling | 4.45 | 8.55 |
| face mesh inference | 36.57 | 60.61 |
| mouth crop | 0.13 | 0.28 |
| 25 fps resample | 0.00 | 0.01 |

Nine more runs at load 15 to 27 gave total p50 29 to 48 ms and mesh inference p50 22 to 36 ms. Those runs also tried 1, 2 and 4 ORT intra-op threads and none was consistently faster, so the setting stays at 1.

Face mesh inference is most of the frame. Dictation and preview share that one inference, so making it cheaper means changing what the recognizer reads (another model, execution provider or cadence). This change leaves it alone.

Not measured: camera dequeue, and GPUI image upload and repaint. `capture-camera --profile [seconds]` times the camera wait, each processing stage and the BGRA conversion on a live camera, and needs the lid open.

## Compared with Swift

Swift publishes a preview at most every 80 ms (`Sources/Comilla/Dictation.swift`, `lastPreview`), which is 10 pictures a second from a 30 fps camera. app-rs has no such cap. When it looked slow, the likely reason is that frames were processed slowly: the earlier measurement (below 12 fps in most runs) was taken at load 17 to 263.

app-rs did lose pictures in two places:

1. The preview took its picture from the 25 fps resampled frames, so at 30 fps input about one frame in six published nothing.
2. The preview was polled on a 40 ms timer, below the camera's frame interval of 33 ms.

## Change

`Update` now carries the crop of every input frame (`crop`), and the preview reads it. `frames`, which dictation reads, is produced as before. The preview poll is 16 ms while a picture is on screen and stays at 40 ms otherwise.

By arithmetic, with a 30 fps camera and processing that keeps up, the ceiling goes from under 25 pictures a second to 30. This has not been measured live, so there are no before and after fps figures.

## Still to check by eye

Smoothness and look of the preview with the lid open, and CPU use while the window repaints at up to 30 per second.
