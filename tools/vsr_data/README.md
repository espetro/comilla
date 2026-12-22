# VSR training data

Turns a video plus its transcript into the layout auto_avsr trains on. Used by M3.4, M3.6 and M4.4. Nothing here downloads a corpus or trains a model.

## Commands

```bash
uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR
uv run tools/vsr_data/crop_video.py manifest.jsonl OUT_DIR --spm-model vocab.model --units vocab_units.txt
uv run tools/vsr_data/export_history.py --history "$HOME/Library/Application Support/Comilla/history.jsonl" --out DIR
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

The M3.4a pilot (`python -m training.pilot`, `ops/training-pilot.md`) does not read this output yet. It looks for one dataset named `comilla`, with `comilla_video_seg16s/` folders and `labels/comilla_train_transcript_lengths_seg16s.csv`, and its reader only opens its own synthetic smoke crops, not MP4. Its contract also says 88x88 crops, where this tool stores 96x96 and leaves the 88x88 crop to the loader. Settle both when the real auto_avsr recipe lands.

A clip is skipped when fewer than 90% of its frames show exactly one face (`--min-coverage`), when the face is lost for 0.32 s or more, or when it runs past 600 frames (`--max-frames`). The converter does not split clips, because it cannot split a transcript.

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

## M4 history exports

`export_history.py` and `History.export` write a versioned bundle (`schema_version` 1):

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
