# YouTube-Commons / YODAS access spike (issue #29, 2026-12-22)

Scope: how to get talking-head video plus aligned transcripts for VSR training data, under the user decision on issue #29 (YouTube fetching approved; prefer streaming/online access to reduce ToS exposure; yt-dlp download is the approved fallback). This is a research note; no bulk fetch was performed. Probes: one HF parquet read, one `yt-dlp --skip-download --write-subs` call against a single video.

## What the sources actually are

**YODAS (ESPnet)** — `espnet/yodas3` / `yodas3.1` on Hugging Face, ~1.1M hours of audio in 102 language directories plus `unk`, CC-BY-4.0 card (videos originally CC-BY-3.0). Layout: WebDataset tars of `.webm` **audio only** under `data/<lang>/audio/`, with per-shard `metadata/*.parquet`. Metadata carries `id` (32-hex, encrypted — not the YouTube video ID), `transcript` as JSON segments with **millisecond start/duration and per-word offsets**, `translation_en`, language IDs, and audio properties. Earlier versions: `espnet/yodas` (v1) and `espnet/yodas2` (v2, 24 kHz). **There is no video and no way back to the YouTube ID**, so YODAS cannot supply the visual track VSR needs. It is audio + timestamped transcript only — useful for audio-side work (TTS driving audio, audio LM), not for `tools/vsr_data`.

**YouTube-Commons (PleIAs)** — `PleIAs/YouTube-Commons` on Hugging Face, ~163 GB of parquet (`cctube_0.parquet` … `cctube_438.parquet`, ~2,063,066 videos / 22.7M transcript rows, 45B words, 71% English originals, Spanish among the covered languages). Verified schema (read `cctube_0.parquet` row group 0):

`video_id`, `video_link`, `title`, `text`, `channel`, `channel_id`, `date`, `license`, `original_language`, `language_id_method`, `transcription_language`, `word_count`, `character_count`.

Three properties matter for VSR:

1. **No timestamps.** `text` is one cleaned transcript blob per row. The corpus indexes and licenses the videos; it does not align text to time.
2. **`video_id` + `video_link` are present**, so each row maps to a specific YouTube video whose CC-BY license is recorded in `license` ("Creative Commons Attribution license (reuse allowed)").
3. **`original_language` vs `transcription_language` can differ** — the corpus mixes original and automatically translated transcripts as separate rows. Row-level check needed: a German video can carry `original_language: en` (uploader metadata) with `transcription_language: de`. For VSR references the transcript must match the *spoken* language; filter on `transcription_language` and treat `original_language`/`language_id_method` as hints, not ground truth. There is no explicit "this row is a translation" flag in the schema — this needs a verification pass (e.g. cross-check against the video's own caption track, which is also the timing source anyway).

So the realistic split is: **YouTube-Commons is the index** (provenance, license, candidate IDs, rough transcript) and **the video + timings come from YouTube itself**.

## Access patterns, ranked

### a. Permissive mirror — does not exist for video

Checked: YouTube-Commons distributes transcripts only; YODAS distributes audio only with encrypted IDs. No HF/Internet Archive mirror of the underlying CC-BY videos was found. This path is closed; YouTube is the only source of the visual track.

### b. Headless-browser / streaming access

What "streaming" can concretely mean here:

- **Caption track only (verified working).** `yt-dlp --skip-download --write-auto-subs --write-subs` fetched a 15 KB VTT for a sample video in seconds. Caption tracks carry word/line timings — this solves transcript-to-video alignment without downloading video. One probe hit HTTP 429 on a second subtitle language; expect rate limiting on bulk use.
- **Video as a stream.** `yt-dlp -f <fmt> -o - <url>` pipes the media to stdout; `ffmpeg -i -` decodes it progressively. `tools/vsr_data/crop_video.py` consumes frames strictly sequentially (`frames()` iterates `cv2.VideoCapture`, never seeks), so a pipe-fed raw frame reader is a small, well-bounded change (~a `--frames-stdin` reader plus timestamp handling). Alternatively `yt-dlp --download-sections "*start-end"` fetches only chosen time ranges — bounded file downloads needing zero pipeline changes.
- **Headless browser.** Driving youtube.com in a real browser session reaches the same googlevideo streams yt-dlp already resolves. It adds bot-detection friction and session management without changing the ToS posture (see below). Not recommended as a distinct path; it is the same access with more moving parts.

### c. yt-dlp download (approved fallback)

Full or sectioned video download to a temp directory, run the existing `crop_video.py` unchanged, delete after crops. Simplest, most robust, highest local footprint and the slowest per-video wall time for long videos. `--download-sections` narrows this substantially: caption timings tell us which ~5–24 s windows are usable, so only those ranges need fetching.

### d. YouTube-Commons "as a corpus"

Already covered: it is directly downloadable from HF (parquet, no auth). The transcript download itself is fully ToS-clean — it is PleIAs' redistribution of CC-BY content.

## ToS posture — honest version

- **Content license:** the videos are CC-BY; PleIAs asserts reuse is allowed and the corpus card is CC-BY-4.0. With attribution (channel, title, video ID — all present per row), reuse of the *content* is licensed.
- **Access method:** YouTube's Terms of Service permit accessing the service only through the provided interface; downloading or programmatic extraction is not an authorized means, regardless of the video's CC license. This applies equally to yt-dlp, `--download-sections`, pipe streaming, and headless-browser playback scraping — none of them is "more allowed" than another; they differ only in bandwidth footprint, disk footprint, and rate-limit exposure. There is no official bulk video-download path for CC content (the YouTube Data API serves metadata, not media).
- **Practical risk:** for free, non-paywalled, CC-marked videos fetched at modest rates for research, the realistic exposure is IP rate-limiting (already observed: 429 on subtitles) and, worst case, an IP block — not a content-license problem, since the content itself is licensed for reuse. The user has already accepted this posture for yt-dlp; streaming reduces footprint but not the ToS question.
- **Register implication:** the *transcripts/provenance index* can be `accepted`-grade (CC-BY, on HF); the *video fetch* stays a `candidate` row whose status reflects "CC-BY content, unofficial access method, user-approved" rather than a clean license.

## Pipeline impact (`tools/vsr_data`)

- **Manifest contract unchanged.** `crop_video.py` takes `video_path` + `transcript` + provenance fields; whatever lands on disk as a video file works today.
- **Segmentation is the real work, not the download.** Videos are minutes long; `crop_video.py` skips clips over `--max-frames` (default 600 = 24 s) and `auto_avsr.py` refuses segments over 400 frames (16 s). YouTube-Commons `text` has no timings, so a manifest builder must: pick candidate rows → fetch the caption VTT (yt-dlp, subs-only) → pick 5–16 s windows with a single visible face and clean speech → emit per-window manifest rows with the caption text as transcript. That builder is new code (~1–2 days including a face-coverage smoke check), independent of which fetch path is chosen.
- **Fetch path cost:** sectioned download ≈ zero pipeline change; full download ≈ zero change but wasteful; stdin streaming ≈ small `frames()` reader change, saves disk not ToS. Recommend sectioned download first; streaming only if disk/rate becomes the bottleneck.
- **Language coverage:** en/es both present; the translation-row ambiguity above must be resolved per video (caption track language is the check).

## Recommendation

1. **Primary:** YouTube-Commons parquet as the candidate index (HF download, CC-BY) → caption-track fetch for timings and reference text → `yt-dlp --download-sections` for just the usable windows → existing `crop_video.py` → temp files deleted after cropping. This is the approved fallback made cheap: bounded downloads, no pipeline changes, honest provenance per clip.
2. **Fallback:** full-video yt-dlp download + ffmpeg cut, if `--download-sections` proves unreliable on DASH streams.
3. **Deferred:** pipe-streaming into a stdin frame reader — viable (`frames()` never seeks) but buys disk savings only, not ToS cover; revisit only if bulk fetch makes storage the constraint.
4. **Not a source:** YODAS (audio-only, encrypted IDs) — keep as an audio-side candidate if TTS/ALM data is ever needed.

Provenance row drafted in `docs/provenance-register.md` (status stays `candidate` until real clips land and per-video license fields are verified).
