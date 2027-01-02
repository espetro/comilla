# English harvest scale (2026-12-31)

The 50–400 h ladder was blocked by queue shape, not by disk. This note is the contract for how harvest jobs run from here.

## What was wrong

One GRID crop held the machine while AMI cut and SSL wave 2 sat on `wait-on` events they did not need. `crop_video.py` rewrote the whole `manifest.jsonl` after every clip (O(n²) USB writes). `ssl_pool mine` walked entire videos at 0.5 s MediaPipe even when the first 90 minutes had no face. YouTube had a single `youtube.com` URL and a 25-video / 170-minute wrapper cap.

GRID and AMI are local disk plus one HTTP mirror. They are not the YouTube bot-check lane.

## Lanes

| Slot | Cap | Work |
| --- | --- | --- |
| `yt-fetch` | 2 | YouTube-Commons, Invidious/Piped fallbacks |
| `cpu-crop` | 8 | GRID/AMI crop, ranking, fingerprints, `hours_en.py` |
| `ami-http` | 1 | Edinburgh AMI mirror |
| `mps:gpu` | 1 | unchanged |

Batch lane is 12 so several crop shards fit next to seats. Each GRID shard uses its own `--repo vsr-en-grid-sI`.

## Code contract

- `crop_video.py` appends one manifest line per kept clip (`append_jsonl` + flock). `--shard I/N` hashes `clip_id`. Resume reads the shared file and skips clips whose crop exists.
- `ssl_pool.py` stops probing a video after 90 s with no face. Download tries `watch_urls()` (youtube.com, Invidious, Piped).
- `ssl_pool mine` defaults to 500 videos / 720 minutes. `0` disables that bound. 25/170 was only the wave-1 wrapper.
- `harvest_queue.py` on `espetro/data-quality-metrics` stays the durable SQLite ledger for captioned fetch→crop→STT. SSL mine keeps `videos.jsonl` until that ledger is wired for unlabeled rows.

## Runtime and detectors (not swapped yet)

Python + MediaPipe remains the crop contract (MouthTracker parity, GRID WER suites). A later bench must beat wall time on a frozen 50-clip GRID set **and** match `vsr-eval-grid-mediapipe` WER before a replacement ships.

Candidates, in order, all MIT/Apache only:

1. OpenCV YuNet (Apache) as a cheap rejector before MediaPipe landmarks.
2. MediaPipe with batched/chunked decode (same weights).
3. LibreYOLO26 if the weight card is MIT/Apache.
4. A compiled inner loop (scriptc, Mojo, Rust/forge) around the same detector, not a new geometry.

InsightFace is NC. Hunyuan / OpenRAIL++ generators stay out. Async/await belongs on HTTP fetch and ledger I/O; the crop inner loop is CPU-bound numpy, so shards beat a single asyncio event loop.

## YouTube fallbacks and other machines

Fetch order: youtube.com → `COMILLA_INVIDIOUS` (yewtu.be) → `COMILLA_PIPED`. PeerTube stays `peertube_fetch.py` (different catalog). Vimeo/PokeTube only if the clip is in an accepted provenance row.

`/tmp/youtube.md` is right that yt-dlp is the control plane, not a proxy: one extraction per video, then section download, paced per IP. Do not raise `yt-fetch` to 8.

Overflow crop: kinosmac-pro (M1, 8 GiB, ~59 GiB free). Orca is up on `:6800` over Tailscale LAN (~7 ms); sshd is still refused, so dispatch with `--on kinosmac-pro`, do not wait on SSH. Send already-cut sections, not GRID trees or YouTube sources. Return only 96×96 gray + 16 kHz audio (~0.4 GiB/h). Two crop workers on that box. ovhcloud (Haswell, 11 GiB, 99 GiB disk) is not for MediaPipe. VPN (Windscribe) is owner-opt-in for the YouTube lane only.

## Evidence still required

- GRID shard wall time vs the 3400 clips/h serial baseline.
- SSL videos aborted at 90 s vs full-probe zeros.
- Invidious/Piped success rate on bot-checked ids.
- Detector bench JSONL before any MediaPipe replacement.
