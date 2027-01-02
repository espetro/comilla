# VSR training data

Turns a video plus its transcript into the layout auto_avsr trains on. Used by M3.4, M3.6 and M4.4. Nothing here downloads a corpus or trains a model.

## Commands

```bash
uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR
uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR --shard 0/4
uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR --spm-model vocab.model --units vocab_units.txt
uv run tools/vsr_data/ingest_grid.py manifest DST DST/crop-manifest.jsonl
uv run tools/vsr_data/hours_en.py --root /Volumes/sddhub/agents/comilla-datasets
uv run tools/vsr_data/export_history.py --history "$HOME/Library/Application Support/Comilla/history.jsonl" --out DIR
uv run tools/vsr_data/to_auto_avsr.py convert EXPORT_DIR OUT_ROOT
uv run tools/vsr_data/to_auto_avsr.py verify OUT_ROOT
uv run tools/vsr_data/proof_auto_avsr.py
uv run tools/vsr_data/test_vsr_data.py
```

The converter needs `ffmpeg` with libx264 on `PATH` and runs on CPU. On first use it downloads the MediaPipe `face_landmarker.task` model (3.8 MB, hash pinned) to `~/.cache/comilla`; `--model-cache` moves it. Video never leaves the machine.

Validated dataset trees (consolidated auto_avsr trees, SentencePiece models, trimmed snapshots worth keeping) live on the internal disk at `~/comilla-datasets/<name>`; harvest intermediates (bulk batches, section videos, raw downloads) stay on the external volume under `/Volumes/<name>/agents/tmp/` as regenerable. Point consolidate/export outputs at `~/comilla-datasets/` by default.

## Input manifest

One JSON object per line. All fields are required strings unless noted.

| Field | Meaning |
|---|---|
| `video_path` | Video of one speaker, unmirrored. Relative paths start at the manifest's folder |
| `transcript` | The words spoken in the whole clip |
| `language` | ISO 639-1 code |
| `speaker_id` | Letters, digits, `.`, `_`, `-`. Stable per person |
| `license` | License of this clip |
| `provenance_id` | The exact dataset name in the `Corpora` table of `docs/provenance-register.md` |
| `split` | `train`, `val` or `test` |
| `clip_id` | Optional. Default is the speaker id plus a hash of path and transcript |
| `section` | Optional `[start, end]` in seconds inside `video_path`. The converter decodes that span directly; no re-encoded section file is needed |
| `audio_path` | Optional aligned audio file used instead of the video's own audio track. AMI uses this for the speaker's headset channel |

The converter checks every row before it opens a video. It rejects the whole manifest if a `provenance_id` has no row, or its status is not `accepted`, `accepted (bootstrap only)`, `accepted (tiny)` or another `accepted (...)` form. `candidate`, `research-only`, `rejected` and `accepted as audio source` do not pass. There is no override.

The gate trusts the `provenance_id` you write. It cannot tell whether a file really comes from that dataset. It also does not write the attribution that CC BY rows require, so keep the `license` values and ship the notices with anything trained on them.

## Output

```
OUT_DIR/
  <dataset>/<dataset>_video/<clip_id>.mp4   96x96 grayscale, 25 fps, AV1 (SVT q30) in mp4
  <dataset>/<dataset>_video/<clip_id>.flac  16 kHz mono FLAC, aligned to the first crop frame
  <dataset>/<dataset>_text/<clip_id>.txt    normalised transcript
  labels/<split>.csv                        dataset,<dataset>_video/<clip_id>.mp4,frames,token ids
  manifest.jsonl                            input fields plus crop_path, text, frames, face_coverage, audio
  skipped.jsonl                             clip_id, video_path, reason
```

Every accepted clip also gets same-stem `.flac` audio next to its `.mp4`, extracted before the source section can be deleted: 16 kHz mono FLAC starting at the first cropped frame and spanning `frames`/25 s. The training driver patches auto_avsr's `load_audio` to prefer FLAC and fall back to legacy `.wav`; existing legacy batches remain readable without rewrites. A section with no audio stream keeps its crop and is marked `"audio": "none"` in `manifest.jsonl` instead of failing the clip. `backfill_audio.py` writes canonical FLAC for sections that still exist under a fetch work dir after the fact; `refetch_audio.py` re-downloads the section window for accepted clips whose section was already deleted, then writes FLAC the same way.

`<dataset>` is a slug of `provenance_id`, so each source stays separable. `OUT_DIR` must be empty. Keep it out of git.

Transcripts are uppercased and lose punctuation except apostrophes. Accented letters stay.

`labels/*.csv` is written only with `--spm-model` and `--units`. There is no default vocabulary: the roadmap (M3.6) wants a new one built from accepted text, and auto_avsr's `unigram5000` is presumed to come from research corpora. auto_avsr's `TextTransform` hardcodes `unigram5000`, so a training run must point it at the same two files. Then use `OUT_DIR` as `root_dir` and pass `train.csv`, `val.csv` and `test.csv` as the label files.

The M3.4a pilot (`python -m training.pilot`, `ops/training-pilot.md`) reads this output after `to_auto_avsr.py convert` renames the folders to the upstream names. Its reader also opens its own synthetic smoke crops, not MP4 pixels; the crop contract now says 96x96 stored and 88x88 at read time, the same as upstream.

A clip is skipped when fewer than 90% of its frames show exactly one face (`--min-coverage`), when the face is lost for 0.32 s or more, or when it runs past 600 frames (`--max-frames`). `--min-crop-inside` can also reject frames whose centre 88x88 crop would map outside the source frame; those crops otherwise contain synthesized black padding. The converter does not split clips by itself, because a transcript needs word timings; corpora with word timings (AMI) should emit face-valid `section` rows, which the converter reads directly from the source video.

## AMI face traces and resegmentation

`ingest_ami.py manifest` uses the meeting-specific speaker-to-closeup mapping from `corpusResources/meetings.xml`; it fails closed when a meeting has no mapping. `ami_faces.py scan` reads each correct closeup once and caches per-frame target-face measurements under `face-traces/`. Trace format 2 includes a mouth-opening ratio (inner lip distance divided by inter-eye distance). Stale traces are rescanned automatically. `ami_faces.py resegment` combines those traces with AMI word timings and movement annotations, and writes word-aligned subclip rows with `section` and `audio_path` fields. Its default AMI gate requires 98% of the centre crop to map inside the source frame, so closeup turns that run off-camera are split out instead of encoded as black triangles. It also rejects a whole subclip when its 90th-percentile mouth-opening ratio is below 0.02, a conservative headset-occlusion check; individual closed-lip frames remain valid because they are normal speech. Feed that manifest straight to `crop_video.py`: it decodes the requested span from the original closeup and extracts the aligned headset channel without writing per-utterance section videos.

`ingest_ami.py cut` remains available for inspection or archival sections. It writes one AV1+FLAC `.mkv` per row and no H.264/PCM twin; the training path does not require those sections.

## auto_avsr training tree (M3.4)

`to_auto_avsr.py` converts an export bundle into the tree upstream's `train.py` reads. Upstream is `mpc001/auto_avsr` at pin `182b62837773ab01052d4ac21ef1d2203ea7d267` (Apache-2.0).

```
EXPORT_DIR/                                  OUT_ROOT/
  <dataset>/<dataset>_video/<clip>.mp4   ->    <dataset>/<dataset>_video_seg16s/<clip>.mp4
  <dataset>/<dataset>_text/<clip>.txt    ->    <dataset>/<dataset>_text_seg16s/<clip>.txt
  labels/<split>.csv                     ->    labels/<dataset>_<split>_transcript_lengths_seg16s.csv
```

Field mapping, one row per label line:

| auto_avsr field | Comes from | Upstream citation |
|---|---|---|
| `dataset` | the export's dataset directory name | `datamodule/av_dataset.py:56` |
| `rel_path` | `<dataset>_video/<clip>.mp4` becomes `<dataset>_video_seg16s/<clip>.mp4` | `datamodule/av_dataset.py:62` joins `root_dir`, `dataset_name` and `rel_path`; `preparation/preprocess_lrs2lrs3.py:118` writes the `_video_seg16s` directory |
| `input_length` | the export's frame count, unchanged | `datamodule/av_dataset.py:56` reads it as the frame count |
| `token_id_str` | the export's space-separated token ids, unchanged | `datamodule/av_dataset.py:56` splits the field on whitespace |

The row is four comma-separated fields and nothing else, because upstream splits it into four names. A quoted token field is stripped on the way in; a fifth comma is refused.

The stored frames stay 96x96 because that is what upstream stores (`preparation/detectors/mediapipe/video_process.py:59-60`). Upstream crops to 88x88 when it reads them (`datamodule/transforms.py:94` random crop for train, `datamodule/transforms.py:102` centre crop for val and test). Nothing is resized or padded, and the centre 88x88 of our frame is exactly upstream's val and test crop, which is the device crop.

A clip longer than one 16 s segment (400 frames at 25 fps, upstream's `seg_vid_len`) is refused. Upstream can split a long take because LRS transcripts carry word timings; ours do not, so the converter does not guess where to cut.

`verify` re-reads a tree with upstream's rules and reports missing media, a `rel_path` outside the video directory and rows longer than a segment.

### Proof

`proof_auto_avsr.py` builds a synthetic export bundle with ffmpeg, converts it, and walks the result the way upstream's data pipeline does: label parse, path resolution, bucket batching under the `--max-frames` budget, and the padded collation (inputs 0.0, targets -1, a 1-D target becomes `[B, 1, T]` and the video `[B, T, C, H, W]`). It runs in CI in about a second and needs no torch.

The authoritative check is upstream's own loader, which needs torch and an upstream checkout:

```bash
git clone https://github.com/mpc001/auto_avsr.git /Volumes/Sandisk/agents/avsr-upstream
git -C /Volumes/Sandisk/agents/avsr-upstream checkout 182b62837773ab01052d4ac21ef1d2203ea7d267
uv venv --python 3.11 /Volumes/Sandisk/agents/venvs/avsr-check
uv pip install --python /Volumes/Sandisk/agents/venvs/avsr-check/bin/python \
    torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 av sentencepiece pytorch-lightning
/Volumes/Sandisk/agents/venvs/avsr-check/bin/python tools/vsr_data/check_upstream_loader.py \
    --upstream /Volumes/Sandisk/agents/avsr-upstream
```

That script loads the converted tree with upstream's `AVDataset`, `CustomBucketDataset` and `collate_pad`, unmodified, and reports the tensor shapes. Both scripts agree: inputs `[3, 40, 1, 88, 88]`, targets `[3, 1, 4]` for the fixture.

## Crop spec and parity with Comilla

The contract is what the app does in `Sources/Comilla/MouthTracker.swift` and `Recording.swift`, because that is what a trained model will see. It differs from upstream auto_avsr `crop_mouth.py`, which fits four points (eyes, nose, mouth) with LMEDS and smooths over a centred 12-frame window.

| Step | Comilla on device | This tool | Parity |
|---|---|---|---|
| Landmarks | Apple Vision, revision 3 | MediaPipe Face Landmarker (the M2.3 pick) | **Differs.** Offset on real faces not measured |
| Faces | exactly one, else no frame | same | Same |
| Anchors | mean of each eye contour; mean of outer and inner lips | same definition on MediaPipe's contour points | Same definition |
| Eye order | mouth lies below the eye line | same | Same |
| Smoothing | trailing 0.24 s at source frame rate, reset after 0.5 s | same | Same |
| Translation | follows the current frame | same | Same |
| Warp | least-squares similarity onto eyes and mouth of the mean face | same reference points | Same |
| Crop | 88x88 around the mouth | 96x96 around the mouth; its centre 88x88 is the device crop | Tested |
| Sampling | bilinear, black outside the frame | same | Tested against the Swift code, within 1 gray level |
| Grayscale | camera luma plane, video range rescaled | OpenCV gray from the decoded file | Close, not identical |
| 25 fps | nearest crop by timestamp, after cropping | same | Same |
| Gaps | 0.32 s ends the utterance | clip skipped | Same threshold |
| Motion gate | trims to the moving-lips span, windows of at most 250 frames | keeps the whole clip | **Differs** |
| Mirroring | unmirrored | input must already be unmirrored | Caller's job |
| Normalisation | `(x/255 - 0.421) / 0.165` in `Engine/Model.cpp` | not stored; auto_avsr's `VideoTransform` applies it | Same values |

Training takes a random 88x88 crop from the 96x96 frame; validation and test take the centre, which matches the device. `crop_video.py --canonical-yaw` is an opt-in experiment, not the canonical corpus default: the runtime crop path does not currently apply the same pose-dependent mirror, and upstream training does not randomly horizontal-flip videos, so using it for training-only data would change the input distribution rather than normalize both sides.

The tests use a drawn face and random pixels. Before the first real training run, record one consented clip, run both the app's tracker and this tool on it, and compare the crops. That is the only way to size the Vision versus MediaPipe difference.

## YouTube-Commons fetch and bulk waves

`youtube_fetch.py` implements the access path from `docs/research/2026-12-22-youtube-streaming-access.md`: filtered YouTube-Commons JSONL in, caption-track timings plus section downloads out, `crop_video.py` face validation after each fetch chunk. Access is public and unauthenticated; CC-BY content licensing does not make bulk extraction an official YouTube interface. Keep modest rates, stop on repeated HTTP 429 or bot checks, and never add cookies, account credentials, CAPTCHA handling or a browser work-around.

`candidate_filter.py` ranks rows for talking-head likelihood before any yt-dlp call. The corpus has no duration or view counts, so the score uses `title`, `channel`, `text` and `word_count`: CC license and matching language fields are hard gates, followed by talking-head keyword, transcript and duration-proxy signals. Known screencast, game and hands-only tutorial phrases are hard visual negatives learned from the first two crop ledgers. The filter cannot prove that a face is present; only `crop_video.py` accepts a clip, at its unchanged default of one trackable face in at least 90% of frames.

Per video, `youtube_fetch.py` makes three yt-dlp calls instead of one per section: `-J` metadata, a subs-only caption fetch, then ONE `--load-info-json` call carrying every `--download-sections` range (output names use `%(section_start)`/`%(section_end)` and are renamed back to clip ids). Politeness sleeps drop to two per video. `WORK_DIR/info/<video>.info.json` keeps each metadata document. If the batched call produces nothing, the fetcher retries the missing ranges with `-f b` and then falls back to per-section calls on the same info JSON, so a single bad range cannot sink a video.

`--face-prefilter THRESHOLD` adds a storyboard face check between caption parsing and section download: the video's sprite sheets are fetched directly from the `-J` document's `sb*` formats, each tile inside a candidate window is run through the same pinned `face_landmarker.task` model `crop_video.py` uses, and the whole video is skipped only when EVERY window's exactly-one-face fraction is below THRESHOLD. Kept videos download all their windows, and windows with no storyboard evidence always keep the video, so the filter only skips on positive proof that no window has a face. Validated on 110 wave-10-to-12 ES videos with known crop outcomes: threshold 0.1 gave 0 false skips and kept all 105 accepted sections while skipping 36 of 55 zero-yield videos. `bulk_wave.py --face-prefilter` passes the flag through. The `fetch_report.jsonl` row gains a `prefilter` object with the threshold, per-window scores and keep/drop counts; skipped videos report `status: "skipped"` with reason `storyboard face prefilter`.

### Reconstructed bulk-s0 and bulk-s1 runs

The durable coordinate records are jobs 423, 439, 443 and 474. `candidate_filter.py` at 56a4c87 replayed the saved corpus with this command and produced a byte-identical `ranked-s0.jsonl` (SHA-256 `4dcf6ed27cc9ad8ee2e68126fc9588060820b6da1461459878650c822f6cb536`, 1,526 rows):

```bash
ROOT=/Volumes/Sandisk/agents/tmp/comilla-yt-bulk
DATA=/Volumes/Sandisk/agents/tmp/comilla-yt-data
uv run tools/vsr_data/candidate_filter.py "$ROOT/rows-s0.jsonl" "$ROOT/ranked-s0.jsonl" --lang en --min-score 0.6

# s0: coordinate job 423, 2026-12-22 17:19:30-20:51:05 CET (12,695 s)
coordinate enqueue --cwd "$PWD" --repo comilla --max-runtime 6h -- \
  uv run tools/vsr_data/youtube_fetch.py "$ROOT/ranked-s0.jsonl" "$ROOT/work" \
    --max-videos 300 --resume

# s0 crop: coordinate job 439, 2026-12-22 21:12:24-21:35:20 CET (1,377 s)
coordinate enqueue --cwd "$PWD" --repo comilla --max-runtime 3h --shell -- \
  "uv run tools/vsr_data/crop_video.py '$ROOT/work/manifest.jsonl' '$DATA/bulk-s0'"
```

A section covers its own cues and nothing else. Auto captions roll (a line stays on screen while the next one is spoken), so each cue ends where the next one starts (plus 0.05 s for the last word's tail), and the 0.3 s lead and trailing pad only use silence between cues. Sections fetched before this change carry about 7 words of the following line that are missing from the transcript; see `docs/research/2026-12-24-asr-validation.md`.

The default fetch settings used by both waves are one longest-caption window per video, 5.0-14.0 s captions plus 0.3 s lead padding, format `b[height<=480]/b`, 4-8 s jittered sleeps, English with strict original/transcription language equality, and no retries for failed video IDs. No `--spm-model/--units` was passed to either crop command. `work/fetch_report.jsonl` was used to construct `ranked-s0-b.jsonl`: filter `ranked-s0.jsonl` to video IDs not present in that report and keep the first 400. This reproduces the same candidate IDs, endpoints `61zzE0QF6uE` through `ULovojf56LE`; any difference in an old JSONL copy is limited to JSON spelling.

```bash
# s1: coordinate job 443, 2026-12-22 21:37:46 to 2026-12-23 00:43:37 CET (11,153 s)
coordinate enqueue --cwd "$PWD" --repo comilla --max-runtime 6h --shell -- \
  "uv run tools/vsr_data/youtube_fetch.py '$ROOT/ranked-s0-b.jsonl' '$ROOT/work-b' --max-videos 400 --resume"

# s1 crop: coordinate job 474, 2026-12-23 11:39:47-11:45:26 CET (340 s)
coordinate enqueue --cwd "$PWD" --repo comilla --max-runtime 3h --shell -- \
  "uv run tools/vsr_data/crop_video.py '$ROOT/work-b/manifest.jsonl' '$DATA/bulk-s1'"
```

| Wave | Raw sections | Face-validated crops | Fetch wall time | Crop wall time |
|---|---:|---:|---:|---:|
| s0 | 213 | 46 (21.6%) | 3 h 31 m 35 s | 22 m 57 s |
| s1 | 343 | 72 (21.0%) | 3 h 5 m 53 s | 5 m 40 s |

The earlier 556 count means downloaded sections, not accepted clips. `work/manifest.jsonl` predates `caption_kind`; `work-b/manifest.jsonl` has 326 automatic-caption and 17 manual-caption rows. The merged accepted manifest has 118 clips (0.4590 h), with three pilot duplicates excluded. Only 1 of those 118 clips has a manual-caption reference in the test split, so the held-out suite remains insufficient; this task did not run the eval harness.

### Resumable waves with bounded disk use

`bulk_wave.py` bounds each chunk, crops it and deletes only section files named by that work directory's ledger. It refuses to start or continue under 5 GiB free on the data volume (exit 75), preserves accepted crops, and can be rerun with the same arguments after interruption. `crop_video.py` resumes its own output by `clip_id`, writes accepted rows atomically after each clip, and does not need deleted section files for previously accepted clips. One fetch process may own a work directory and one crop process may own a crop batch at a time.

```bash
# Each lane stays on the default 4-8 s jittered yt-dlp pacing. Use disjoint
# candidate slices/work dirs and at most two lanes; increase only with evidence.
coordinate enqueue --cwd "$PWD" --repo comilla --lane batch --slot youtube:fetch --max-runtime 90m -- \
  uv run tools/vsr_data/bulk_wave.py "$ROOT/ranked-next-a.jsonl" "$ROOT/work-c" \
    "$DATA" bulk-s2 --max-videos 240 --chunk 24 --windows-per-video 3
```

The runner intentionally has no persistent disk-wait loop: on a low-disk exit, free space or retry later rather than leaving an unwatched process. A coordinator that owns the queue must arrange completion mail; for Orca, use a wrapper that sends `--to bot:<owner> --type question --chat new --body-file <report>` on every exit. Do not delete crop outputs to reclaim space. Section intermediates under the completed work directories are safe to delete after their ledgers and crop outputs have been checked.

### Trimming pre-fix caption windows

Crops made before the window fix carry the next caption line's speech at the tail (median ~2 s) and up to 0.3 s of the previous line at the head. `trim_overhang.py` recomputes each row's correct window from the saved caption files (no network), cuts the head and tail frames at the canonical AV1 q30 storage point, and updates `frames`, `section` and `labels/*.csv` to match. Pass a copy of a live batch; the tool marks clips it cannot verify (`offset_unknown`, `too_short`, `no_captions`, `unmatched`) instead of touching them.

```bash
CAPTIONS="/Volumes/Sandisk/agents/tmp/comilla-yt-bulk/work /Volumes/Sandisk/agents/tmp/comilla-yt-bulk/work-b ..."
uv run tools/vsr_data/trim_overhang.py --captions $CAPTIONS --batch OUT_DIR --dry-run
uv run tools/vsr_data/trim_overhang.py --captions $CAPTIONS --batch OUT_DIR
# a converted auto_avsr tree needs the crop manifests it was built from:
cat bulk-s0/manifest.jsonl bulk-s1/manifest.jsonl ... > reference.jsonl
uv run tools/vsr_data/trim_overhang.py --captions $CAPTIONS --tree TREE_DIR --reference reference.jsonl
```

### Merging accepted crops into auto_avsr

`dataset_manifest.py` scans crop batches, checks the provenance register and assigns stable speaker-disjoint splits. It does not fill or run eval suites here. `kaggle_export.py` combines batches without copying media on the same APFS volume and writes tokenized export CSVs; `to_auto_avsr.py` converts and verifies the training tree. The export carries each clip's same-stem `.flac` (or legacy `.wav`) when the batch has one, and the converted tree keeps it beside the mp4 in `<dataset>_video_seg16s/`, which is where `ssl_prepare.py`'s output and the patched auto_avsr `load_audio` look for it. Start from the accepted `bulk-s0` and `bulk-s1` crops, not the 46-clip initial `comilla-vsr-autoavsr` tree.

```bash
python3 tools/vsr_data/dataset_manifest.py "$DATA" \
  --out "$DATA/dataset-manifest.json"  # deliberately no --suite and no eval run
uv run tools/vsr_data/kaggle_export.py \
  --batch "$DATA/bulk-s0" --batch "$DATA/bulk-s1" \
  --splits "$DATA/dataset-manifest.json" \
  --export-dir /Volumes/Sandisk/agents/tmp/comilla-vsr-export-v3 \
  --spm-dir /Volumes/Sandisk/agents/tmp/comilla-vsr-spm-v3
uv run tools/vsr_data/to_auto_avsr.py convert \
  /Volumes/Sandisk/agents/tmp/comilla-vsr-export-v3 \
  /Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr-v3
uv run tools/vsr_data/to_auto_avsr.py verify /Volumes/Sandisk/agents/tmp/comilla-vsr-autoavsr-v3
```

For a new export, also copy `labels/unigram5000.model` and `labels/unigram5000_units.txt` into the auto_avsr tree, as the prior tree does. New token IDs invalidate old label-token compatibility; regenerate all labels together and keep the model/units beside them. Add more `--batch` arguments in deterministic order as waves complete, then rerun the manifest/export/convert/verify sequence into fresh output directories. `dataset-manifest.json` is the count and hours ledger for the accepted crop batches; the auto_avsr CSV frame counts provide the equivalent totals for the converted tree.

### One-shot consolidation

`consolidate.py` runs the steps above over every `DATA_ROOT/*/manifest.jsonl` at once. It hardlinks the batches into a snapshot, trims the snapshot (video and audio), drops any clip that fails validation or whose caption window cannot be verified, then exports, converts and verifies a fresh tree with `manifest.json` counts. The live batches are not modified. `--extend TREE` updates an existing tree in place with that tree's tokenizer, and `--exclude-batch` skips batches a fetch job is still writing.

```bash
uv run tools/vsr_data/consolidate.py "$DATA" /Volumes/Sandisk/agents/tmp/comilla-vsr-v4 \
  --captions "$ROOT"/work*
```

`youtube_fetch.py` extracts each video once, asks for all its sections in one `yt-dlp` call, and with `--cache-dir DIR` keeps the sections so a later run does not download them again. Fetches use youtube.com only; public Invidious/Piped instances are not a programmatic fallback. A bot check or 429 exits 75 and leaves the video untried.

`crop_video.py` appends each accepted row to `manifest.jsonl` (flock + fsync) and takes `--shard I/N` so several `cpu-crop` workers share one OUT_DIR. Do not rewrite the file from a shard.

GRID speakers `s1`/`s2`/`s4`/`s29` stay out of `ingest_grid.py` training manifests. AMI ingest is `ingest_ami.py`. Neither crop job should `--wait-on` a YouTube fetch.

For long harvests, `harvest_queue.py` runs fetch, crop and STT from a SQLite queue that survives being killed, retries failed videos with backoff, pauses on a block and stops after `--max-blocks` in a row. Run it as a coordinate job:

```
uv run tools/vsr_data/harvest_queue.py add WORK candidates.jsonl
coordinate run -- uv run tools/vsr_data/harvest_queue.py run WORK --lang es --asr-bin transcribe-cli --model parakeet-ultra-Q8_0.gguf --cache-dir CACHE
uv run tools/vsr_data/harvest_queue.py report WORK
```

`report` totals fetch, crop and STT outcomes by reason; per-item rows, with transcripts and errors, are in the `events` table of `WORK/harvest.sqlite`. Candidate filtering, caption windowing and dataset builds are not in that ledger.

## What `section` means in a crop manifest

`section` is `[start, end]` in seconds of the original recording. `video_kind` says what `video_path` is:

- `"source"`: the full recording. `crop_video.py` decodes only the span, resampled to 25 fps (AMI closeups, Internet Archive).
- `"section"`: a file already cut to the span. It is read whole and `section` is only provenance (YouTube, pseudo-labels, the oversize Internet Archive fallback).

Rows without `video_kind` are read as `section` when the file is `videos/<clip_id>.*` or `sections/<clip_id>.*`, which is how the fetchers named cut files, and as `source` otherwise.

## Internet Archive fetch (2026-12-24)

`archive_fetch.py` is the same pilot shape for archive.org items: candidates JSONL in, SubRip-captioned whole sources plus `manifest.jsonl` out. It exists because `format:"SubRip"` items with permissive `licenseurl` values number in the tens of thousands, and the `gov.*` film collections (`gov.house.*` hearings, `usgovfilms`, `fedflix`) are US federal works — public domain under 17 U.S.C. 105. Source survey and license analysis: `docs/research/2026-12-24-permissive-video-sources.md`.

```bash
# candidates.jsonl: one archive.org row per line (identifier, licenseurl, title)
# licenseurl must be CC0 / public-domain / CC BY; NC/SA/ND rows are skipped
uv run tools/vsr_data/archive_fetch.py candidates.jsonl WORK_DIR --max-items 8
uv run tools/vsr_data/crop_video.py WORK_DIR/manifest.jsonl OUT_DIR
```

Per item it reads `archive.org/metadata/<id>`, picks the smallest playable video (prefers `.ogv`), picks a SubRip/VTT caption (prefers non-`asr` files), parses cues with the YouTube fetcher's parser, and downloads the whole source to `WORK_DIR/downloads/`. No H.264/AAC section is cut: every window is a manifest row pointing at that file with `video_kind: "source"`, and `crop_video.py` decodes the span from it. Only a source above `--max-source-mb` (1536 MiB), or a run with `--no-whole-file`, is cut into `videos/` over HTTP range requests (`video_kind: "section"`). `--min-free-gib` exits 75 before a download that would eat into the reserve. Manifest rows carry `video_id`, `section`, `caption_kind` (`subs` for uploaded captions, `auto` for `*.asr.srt` machine captions) and `source_file`; `provenance_id` is `Internet Archive gov.us film collections` for `gov.*`/congress items and `Internet Archive permissive uploads` otherwise. Both register rows are `candidate`, so `crop_video.py` refuses the manifest until a row is promoted — that gate is intentional; the gov.* subset needs the third-party-content legal read recorded in the research doc first.

`archive_wave.py CANDIDATES WORK_DIR DATA_ROOT BATCH` runs fetch, face-size gate and crop in bounded chunks. At most one chunk of sources is on disk: a source is deleted once every row that reads it is accepted (`manifest.jsonl`), skipped (`skipped.jsonl`) or gated (`prefilter-skipped.jsonl`), a failed crop keeps them all, and the next run crops leftovers before it downloads anything. A standalone `archive_fetch.py` run keeps its sources. It still uses the staging register described in its docstring; the real register is untouched.

Proof run 2026-12-24: 8 `gov.house.*`/House-hearing items, 8 clips of 13-15 s each, all `caption_kind: "auto"` (archive.org captions are ASR-generated; none of the sampled items had official captions).

## PeerTube unlabeled pool and ASR pseudo-labels (2026-12-24)

`peertube_fetch.py` covers the top unlabeled-pool source from `docs/research/2026-12-24-permissive-video-sources.md`: PeerTube instances expose a per-video `licence.label` in the public API and carry long-form talking-head volume with no caption track. It pages `/api/v1/videos?sort=-publishedAt` on each instance in an instances file (one base URL per line), keeps only `Attribution` (CC BY), `CC0`, `Public domain` and `Free of known copyright restrictions` labels — every NC/SA/ND/ARR/unknown variant is rejected — ranks survivors on the candidate_filter.py keyword heuristics plus the API's real `duration`, and downloads the smallest audio+video MP4 exposed by the video detail, whether progressive or fragmented HLS, one instance at a time with jittered sleeps. It pauses with exit 75 under 5 GiB free, and `fetch_report.jsonl` makes `--resume` skip reported videos.

```bash
# instances.txt: one PeerTube base URL per line
uv run tools/vsr_data/peertube_fetch.py instances.txt WORK_DIR --max-videos 20 --lang en
```

The manifest rows are the `crop_video.py` shape but with `transcript: ""` and `label_source: "pending-asr"` — PeerTube has no transcripts, so `pseudo_label.py` must run next. Parakeet returns one segment per file, so the speech-localisation pass splits each video's wav into 10 s chunks (`--chunk-s`), batch-transcribes them with the same `transcribe-cli` + parakeet model as `asr_validate.py`, and feeds speech-bearing chunks to `windows_from_cues`. Each chosen window is cut to `sections/` (audio kept — `crop_video.py` derives the SSL wav from it) and re-transcribed alone so the transcript matches the clip. It writes `manifest.pseudo.jsonl` (crop-ready rows marked `caption_kind: "auto"`, `label_source: "asr-pseudo"`), `pseudo_labels.csv` (the transcript ledger) and `pseudo_report.jsonl` (yield + timing, resumable via `--resume`). `--face-gate` probes `crop_video`'s detector for coverage without writing crops; `--delete-sources` removes whole-video intermediates after sectioning.

```bash
uv run tools/vsr_data/pseudo_label.py WORK_DIR \
  --asr-bin /Volumes/Sandisk/agents/cache/comilla-asr/transcribe-cli \
  --model /Volumes/Sandisk/agents/cache/comilla-asr/parakeet-tdt-0.6b-v3-Q8_0.gguf \
  --face-gate --delete-sources
uv run tools/vsr_data/crop_video.py WORK_DIR/manifest.pseudo.jsonl OUT_DIR
```

Pseudo-labels are training data, never references: `caption_kind: "auto"` keeps them out of the M3.5 held-out suite, and the `PeerTube` register row stays `candidate` until per-instance review, so `crop_video.py` refuses the batch until promotion — the intended gate. Every accepted clip gets the same-stem 16 kHz mono FLAC beside its crop mp4 (aligned to the first cropped frame), the layout `ops/vsr_train/ssl_prepare.py` consumes for SSL pretraining. WER implications of ASR pseudo-labels vs manual captions are in `docs/research/2026-12-24-vsr-scaling-plan.md` §1c (auto_avsr: teacher choice mattered less than volume).

### PeerTube SSL wave planner (candidate/staging)

`peertube_wave.py` turns instance/query scans into disjoint `sources-seatM.jsonl` files for `ssl_pool.py mine`. It deduplicates federated uuids, keeps `license` / `provenance_id` / `instance`, and prints coordinate enqueue commands. It never starts a harvest and it does not promote `docs/provenance-register.md`. PeerTube rows remain candidate/staging until that register is promoted; `ssl_pool.py mine` skips them with `provenance is not accepted` until then.

```bash
# scans.jsonl: peertube_fetch --dry-run lines, or catalog dumps with licence/language fields
uv run tools/vsr_data/peertube_wave.py plan scans.jsonl WAVE --seats 1 --per-seat 20
uv run tools/vsr_data/peertube_wave.py emit WAVE
# after a coordinator-run fetch (not started here):
uv run tools/vsr_data/peertube_wave.py sources WAVE/work-sources-seat0/manifest.jsonl WAVE/mine-sources-seat0.jsonl
```

`emit` uses `--lane batch` and `--slot cpu-crop` for the mine job. It does not use `yt-fetch` or youtube.com / Invidious / Piped. `peertube_fetch.py --only SEAT.jsonl` keeps the fetch on the planned ids.

Pilot evidence, 2027-01-01, work dir `/Volumes/sddhub/agents/tmp/vsr-en-peertube-ssl-pilot`: two CC-BY English videos from framatube.org (federated LibreOffice / Open-Source-Privacy talks) produced **88 unlabeled clips**, **632.96 pool seconds** from **1286 source seconds** (~49% SSL yield), stored as canonical AV1+FLAC. The list page that fed the fetch had **42 rows**; **2** passed licence/language/heuristic pre-filter and downloaded (2/42 ≈ 4.8% catalog yield per scanned row). `mine.out` reported `pool_per_video_hour` 0.492. Those pool rows stay out of shipping until the PeerTube register row is promoted.

## Unlabeled SSL pool

SSL pretraining needs video and audio only, so `ssl_pool.py` ignores captions. It probes a whole video every 0.5 s, keeps spans where exactly one face with an eye distance of 20 px or more is on screen, ends a span when the face goes or the shot changes, cuts spans into parts of at most 16 s and drops those under 2 s. Each part then goes through the same crop and FLAC extraction as the labeled chain. A part where the face is lost between two probes fails the crop check and is counted under `rejected`.

```bash
uv run tools/vsr_data/ssl_pool.py sources DATA_ROOT BULK_DIR sources.jsonl --max-duration 1200
uv run tools/vsr_data/ssl_pool.py candidates ranked.jsonl BULK_DIR new.jsonl --limit 500
uv run tools/vsr_data/ssl_pool.py mine sources.jsonl --max-videos 500 --max-minutes 720
uv run ops/vsr_train/ssl_prepare.py OUT_DIR ~/comilla-datasets/comilla-ssl-pool/pool_manifest.jsonl --limit 1000000
```

Downloads and temporary sections are deleted per video. To keep them off the internal disk, pass `--work /Volumes/<name>/agents/tmp/<task>` to `mine`.

`sources` lists videos that already gave labeled clips, with those sections, so the report can say how much time is new. `candidates` turns unfetched CC, English rows into the same shape (`--limit 0` writes every unused id). `mine` takes any JSONL rows with `video_id`, `speaker_id`, `license` and `provenance_id` (plus `video_path` for a local file), applies the register and CC licence gates, downloads one video at a time through `watch_urls`, deletes it after cropping and stops under 5 GiB free. It aborts a probe after 90 s with no face. Defaults are an overnight job (`--max-videos 500`, `--max-minutes 720`); `0` on either flag turns that bound off. Bot checks, 429s and transient download failures count toward `--max-fetch-failures` (default 5); terminal unavailable/private/removed videos are marked `fetch: unavailable` in `videos.jsonl`, do not count against the lane and are not retried unless `--retry-terminal` is passed. The old 25/170 wrapper was a first-wave safety cap, not a pool limit. Run it as a coordinate job on `yt-fetch`. It resumes: finished videos are listed in `videos.jsonl`. `--crop-workers N` (2 to 4, default 1) crops one video's segments in N processes, each with its own MediaPipe instance; probing and downloading stay serial, and manifest rows keep segment order.

The pool is unlabeled only. Its rows carry `unlabeled: true` and live in `pool_manifest.jsonl`; never add them to a labeled, eval or fine-tuning set. Keep its CC BY attribution (`license`, `video_id`, `speaker_id` in each row) with anything trained on it.

### Per-machine configuration (`miner.py`, spike)

`miner.py` runs the same mining code as stages and reads everything machine-specific from one TOML file in `ops/miner/`: pool, work, cache and model paths, volumes that must be mounted, worker counts, limits, fetch-failure threshold, free-disk floor and queue slots. Crop geometry, face gates and output formats are not configurable. `ssl_pool.py mine` is unchanged and can share a pool with it.

```bash
uv run tools/vsr_data/miner.py check --config ops/miner/local.toml
uv run tools/vsr_data/miner.py plan --config ops/miner/local.toml sources.jsonl   # prints commands, runs nothing
uv run tools/vsr_data/miner.py plan --staged --config ops/miner/local.toml sources.jsonl
```

`run` takes one video through every stage, as `mine` does. `acquire`, `segment` and `publish` split it: they hand videos over under `work_root/staged/`, `acquire` waits while `max_staged` videos are unpublished, and each stage exits after `idle_exit_s` without work (`acquire` with exit 75 if its backlog stops draining). In every stage `--shard` splits by a hash of the video id, so it is not the same split as `mine --shard`. Give every concurrent process its own shard. On the remote host, `pool_merge.py REMOTE_POOL batch.tar.gz --pack` seals the pool-shaped batch without locks or temporary files. After pull-back and unpack, `pool_merge.py REMOTE_POOL POOL` copies its crop media into the canonical pool, appends only unseen video rows and writes merge-aware report rows. It refuses path traversal, missing media and conflicting bytes; use `--dry-run` before the real merge. `[transfer]` still records machine-specific staging and return locations.

## Checking transcripts against the audio

`asr_validate.py` transcribes each section video with a local ASR and marks the clip `pass`, `flag`, `reject` or `no_media`. Run it on a fetch work directory before cropping, while the section videos still exist (`--refetch` downloads them again if not). The ASR text only goes into the verdict file. Method, thresholds, build steps and results are in `docs/research/2026-12-24-asr-validation.md`.

```bash
uv run tools/vsr_data/asr_validate.py WORK_DIR --out WORK_DIR/asr_verdicts.jsonl \
  --asr-bin .../transcribe-cli --model .../parakeet-tdt-0.6b-v3-Q8_0.gguf
```

## Accepted-dataset manifest and the M3.5 suite

`dataset_manifest.py` turns cropped clips plus the provenance register into `dataset-manifest.json`, and fills the held-out eval suite from it. Both are generated; do not edit them by hand. It needs only the standard library, plus `ffmpeg` once the suite has enough clips to be written.

```bash
python3 tools/vsr_data/dataset_manifest.py DATA_ROOT --suite eval/suites/shipping-permissive-v1.json
```

`DATA_ROOT` holds any number of `crop_video.py` output directories. Run `crop_video.py` once per fetch batch into its own directory under it:

```
DATA_ROOT/
  <batch>/manifest.jsonl                        read; rows carry crop_path, text, frames, provenance_id, license
  <batch>/<dataset>/<dataset>_video/<clip>.mp4  96x96 crops
  dataset-manifest.json                         written (--out to move it)
```

Manifest rows without `crop_path` (a `youtube_fetch.py` work directory) are counted in `uncropped_rows` and otherwise ignored.

A clip gets in only if its `provenance_id` names a `## Corpora` row with status `accepted` or `accepted (...)`, and its own licence has no NC, SA, ND, GPL or research-only wording. Everything else is listed in `excluded` with the reason, including crops on disk that no manifest row names, and duplicates. User history exports stay out until their register row is accepted.

Manifest (`schema_version` 1):

```
version         hash of the clip list; same data and register give the same file
split_policy    {unit, salt, test_share, val_share}
totals          {clips, speakers, frames, hours, splits}
sources         {register row name: same shape as totals}
uncropped_rows
clips[]         {id "<dataset>/<clip_id>", source, license, provenance_row {name, status}, language,
                 speaker_id, video_id, caption_kind, frames, split, path (under DATA_ROOT), sha256, text}
excluded[]      {where, clip_id, source, reason}
```

### Split policy

Whole speakers are held out: a salted hash of source and speaker id puts about 10% of speakers in `test` and 5% in `val`. Clips that share a source video are joined into one group, and a group is held out if any of its speakers hashes that way. Adding data never moves a clip out of `test`. Speaker identity is not matched across corpora, and on YouTube it means the channel.

Training must take splits from this manifest. The `split` field in input manifests, and so `labels/<split>.csv` from `crop_video.py`, is ignored here and does not protect the held-out set.

### M3.5 suite

The suite gets the `test` clips in its language, leaving out sources marked bootstrap-only (GRID's fixed grammar) and references that are not manual captions: YouTube-Commons clips need `caption_kind: "subs"`, so clips fetched before that field existed are held back. Until there are 50 eligible clips from 10 speakers (`min_clips` and `min_speakers` in the suite's `data` block) the suite has no clips directory, `data.status` is `insufficient-data`, and `eval/run.py run` fails without writing a record. Once over both floors, the centre 88x88 of each crop is written as `.gray` into `eval/datasets/shipping-permissive-v1/clips/` (local, gitignored) with `references.jsonl` (committed). `data.held_back` counts why other accepted clips stayed out.

On the three pilot clips:

```
dataset-manifest.json: version 993c3ba6464bc054, 3 clips, 0.0111 h, splits {'train': 3}, 0 excluded
eval/suites/shipping-permissive-v1.json: insufficient-data, 0/50 clips, 0/10 speakers
```

## M4 history exports

`export_history.py`, `History.export` and the GPUI shell (`app-rs/src/export.rs`) write a versioned bundle (`schema_version` 1):

```
DIR/
  manifest.json       schema_version, counts, date range, consent flags, research-only provenance
  entries.jsonl       timestamp, language, original, corrected, latency_ms, model_id, crop_status
  labels/train.csv    auto_avsr layout (`dataset,rel_path,input_length,token_id_str`); empty today
```

The command never changes the history file, refuses if `DIR` already exists, and writes the files readable by the owner only. The output contains private dictation text. Keep it on this Mac and out of git. The Swift API (`History.export`) also refuses when Record history is off, even if a leftover `history.jsonl` is still on disk.

| Entry field | From history |
|---|---|
| `original` | `final_text` |
| `corrected` | `final_text` with `corrections` applied, or null |
| `transcript` | the corrected text if any, else `original` |
| `language` | `language` |
| `model_id` | `model_version` |
| `latency_ms` | `latency_ms` (decode latency, not utterance length) |
| `duration_ms` | **null** (no video) |
| `license` | `user-owned` |
| `provenance_id` | the user-captured row in the register |
| `speaker_id` | not recorded; `--speaker-id` |
| `split` | not recorded; assign later |
| `video_path` | **null** |
| `crop_status` | `no_crops` |

`manifest.json` labels the checkpoint provenance `research-only` and `trainable: false`. Consent flags record that history was on, that video capture is not offered, and that the bundle is local-only.

**No exported row is trainable today.** History stores no video, by design. Every entry is flagged `no_crops`. `labels/train.csv` is written in the auto_avsr layout so a later crop step can fill it, and it has zero rows until that exists. Filling `video_path` needs a separate video capture feature with its own opt-in consent, which is not in this tool. The converter would reject these rows twice over: no video, and the register row is still `candidate`.

`label_source` matters. `model_output` means nobody checked the text: it is output from the current research-only model, and must not be used as a training label for a permissive model. `user_corrected` means the user edited the held words in review before insert. Even a corrected row is only checked where the user changed something. AX cannot see edits made in the destination field after insertion.

## Licences

The code here is written against `MouthTracker.swift` and the auto_avsr format; no third-party source is copied. MediaPipe (Apache-2.0) does detection. Its task model has a row in the register. NumPy, SentencePiece and OpenCV (pulled in by MediaPipe) are dependencies, not vendored. `ffmpeg` is an external program and nothing from it ships.
