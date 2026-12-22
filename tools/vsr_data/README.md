# VSR training data

Turns a video plus its transcript into the layout auto_avsr trains on. Used by M3.4, M3.6 and M4.4. Nothing here downloads a corpus or trains a model.

## Commands

```bash
uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR
uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR --spm-model vocab.model --units vocab_units.txt
uv run tools/vsr_data/export_history.py --history "$HOME/Library/Application Support/Comilla/history.jsonl" --out DIR
uv run tools/vsr_data/to_auto_avsr.py convert EXPORT_DIR OUT_ROOT
uv run tools/vsr_data/to_auto_avsr.py verify OUT_ROOT
uv run tools/vsr_data/proof_auto_avsr.py
uv run tools/vsr_data/test_vsr_data.py
```

The converter needs `ffmpeg` with libx264 on `PATH` and runs on CPU. On first use it downloads the MediaPipe `face_landmarker.task` model (3.8 MB, hash pinned) to `~/.cache/comilla`; `--model-cache` moves it. Video never leaves the machine.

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

The converter checks every row before it opens a video. It rejects the whole manifest if a `provenance_id` has no row, or its status is not `accepted`, `accepted (bootstrap only)`, `accepted (tiny)` or another `accepted (...)` form. `candidate`, `research-only`, `rejected` and `accepted as audio source` do not pass. There is no override.

The gate trusts the `provenance_id` you write. It cannot tell whether a file really comes from that dataset. It also does not write the attribution that CC BY rows require, so keep the `license` values and ship the notices with anything trained on them.

## Output

```
OUT_DIR/
  <dataset>/<dataset>_video/<clip_id>.mp4   96x96 grayscale, 25 fps, lossless H.264
  <dataset>/<dataset>_text/<clip_id>.txt    normalised transcript
  labels/<split>.csv                        dataset,<dataset>_video/<clip_id>.mp4,frames,token ids
  manifest.jsonl                            input fields plus crop_path, text, frames, face_coverage
  skipped.jsonl                             clip_id, video_path, reason
```

`<dataset>` is a slug of `provenance_id`, so each source stays separable. `OUT_DIR` must be empty. Keep it out of git.

Transcripts are uppercased and lose punctuation except apostrophes. Accented letters stay.

`labels/*.csv` is written only with `--spm-model` and `--units`. There is no default vocabulary: the roadmap (M3.6) wants a new one built from accepted text, and auto_avsr's `unigram5000` is presumed to come from research corpora. auto_avsr's `TextTransform` hardcodes `unigram5000`, so a training run must point it at the same two files. Then use `OUT_DIR` as `root_dir` and pass `train.csv`, `val.csv` and `test.csv` as the label files.

The M3.4a pilot (`python -m training.pilot`, `ops/training-pilot.md`) reads this output after `to_auto_avsr.py convert` renames the folders to the upstream names. Its reader also opens its own synthetic smoke crops, not MP4 pixels; the crop contract now says 96x96 stored and 88x88 at read time, the same as upstream.

A clip is skipped when fewer than 90% of its frames show exactly one face (`--min-coverage`), when the face is lost for 0.32 s or more, or when it runs past 600 frames (`--max-frames`). The converter does not split clips, because it cannot split a transcript.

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

Training takes a random 88x88 crop from the 96x96 frame; validation and test take the centre, which matches the device.

The tests use a drawn face and random pixels. Before the first real training run, record one consented clip, run both the app's tracker and this tool on it, and compare the crops. That is the only way to size the Vision versus MediaPipe difference.

## YouTube-Commons pilot fetch (issue #29)

`youtube_fetch.py` implements the access path from `docs/research/2026-12-22-youtube-streaming-access.md`: a filtered JSONL of YouTube-Commons rows in, caption-track timings plus section downloads out, `crop_video.py` unchanged. It is a pilot tool — run it on a handful of videos, not a corpus.

```bash
# candidates.jsonl: one YouTube-Commons row per line (video_id, license,
# transcription_language, original_language, channel_id, title are read)
uv run tools/vsr_data/youtube_fetch.py candidates.jsonl WORK_DIR --max-videos 12
uv run tools/vsr_data/crop_video.py WORK_DIR/manifest.jsonl OUT_DIR
```

Per video it calls `yt-dlp` three times with jittered sleeps: `-J` for duration and caption-track availability, a subs-only caption download (`json3` preferred, `vtt` fallback), then `--download-sections "*start-end"` for the chosen window into `WORK_DIR/videos/`. Rows are skipped unless the `license` field says Creative Commons and both `original_language` and `transcription_language` equal `--lang` (the corpus mixes original and machine-translated transcripts with no explicit flag; `--allow-original-mismatch` relaxes this). Windows are continuous-speech caption spans padded 0.3 s, 5–14 s, one per video by default. The emitted `manifest.jsonl` carries `video_id` and `section` extra fields for provenance; `crop_video.py` ignores fields it does not know.

Requirements: `yt-dlp` on PATH, `ffmpeg`/`ffprobe`, and a JavaScript runtime for yt-dlp (`deno` or `node`; without one the extractor misses formats). No cookies, no auth, public videos only. The network path is not covered by tests; `test_vsr_data.py` covers caption parsing, window selection and the license/language gates offline. Rate limits are real — the spike saw HTTP 429 on a second-language probe — so keep `--sleep` on and abort rather than retry-storm. Videos are the caller's to delete after cropping; the pilot keeps them under `WORK_DIR` on the external volume.

### Candidate pre-filter and bulk runs

`candidate_filter.py` ranks YouTube-Commons rows for talking-head likelihood before any yt-dlp call. The corpus carries no duration or view counts, so it scores on `title`, `channel`, `text` and `word_count`: Creative Commons license and matching language fields are hard gates (same rules as the fetcher), then weighted keyword hits (podcast/interview/lecture/tutorial up, music/gameplay/film/compilation down), transcript features (pronoun density, punctuation, unique-word ratio against lyrics and repetitive speech) and a word_count duration proxy. Output rows gain `vsr_score`, `vsr_reasons` and `vsr_est_minutes`.

```bash
# score a shard of corpus rows (deterministic: score desc, then video_id)
uv run tools/vsr_data/candidate_filter.py rows.jsonl ranked.jsonl --lang en --min-score 0.6

# bulk fetch: same fetcher, bigger --max-videos, polite single-stream pacing
uv run tools/vsr_data/youtube_fetch.py ranked.jsonl WORK_DIR --max-videos 300 \
    --windows-per-video 1 --sleep 4 8
```

The filter cannot see faces or screencasts. On the 12-video pilot set its top scores were the usable clips, but a sports interview and a screencast tutorial still ranked mid-pack; expect the pilot's ~25% usable yield to improve, not reach certainty. Every manifest row keeps `channel_id`/`video_id`/`license` provenance fields unchanged.

Bulk runs belong in a `coordinate` job, not a foreground shell:

```bash
coordinate enqueue --cwd /path/to/comilla --max-runtime 6h --max-attempts 2 -- \
  uv run tools/vsr_data/youtube_fetch.py ranked.jsonl /Volumes/<vol>/comilla-yt-bulk \
    --max-videos 300 --resume
```

`--resume` is the checkpoint: report and manifest rows are appended per video, so a killed or timed-out job loses at most the in-flight video; rerun the same command and it skips every `video_id` already in `WORK_DIR/fetch_report.jsonl` (`done`/`skipped` always, `failed` only with `--retry-failed`). `--dry-run` prints the pending plan without network. After the run, `crop_video.py WORK_DIR/manifest.jsonl OUT_DIR` is unchanged, and `WORK_DIR/fetch_report.jsonl` is the per-video outcome ledger for yield analysis.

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
