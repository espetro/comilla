# ASR validation of harvested (video, transcript) pairs

Date: 2026-12-24. Tool: `tools/vsr_data/asr_validate.py`. Data: the YouTube-Commons English clips from the bulk fetcher. These are data-screening statistics, not recognition quality claims, and no eval score record was written.

## Summary

- 23 of 218 scored clips (10.6%) should be rejected: the caption is not what is said (20) or there is no speech (3).
- A larger problem is in our own fetcher. Most auto-captioned clips contain speech after the transcript ends: median 7 words, about 13 to 15% of the transcript length in the two main samples. Those training labels are truncated.
- Fix the window selection in `youtube_fetch.py` before fetching more, then run this check before `crop_video.py`.

## Method

1. ffmpeg extracts 16 kHz mono audio from each section video.
2. Parakeet TDT 0.6b v3 (Q8_0 GGUF) transcribes it through `transcribe-cli` from [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) at `fcdf11c`, on CPU with 4 threads. Model and license are in the provenance register.
3. Both texts are normalized: NFKC, lowercase, punctuation removed, caption annotations such as `[Applause]` and `>>` removed, fillers (`uh`, `um`) removed, digits spelled out for English.
4. `mismatch` is the word edit distance over the longer text. `core_mismatch` is the same but words heard before the first or after the last captioned word cost nothing. `lead_extra` and `trail_extra` count those words. `token_f1` is reported for reference and does not affect the verdict.

| Verdict | Rule |
|---|---|
| reject `no_speech` | ASR hears fewer than 3 words |
| reject `text_mismatch` | `core_mismatch` > 0.30 |
| flag `partial_mismatch` | `core_mismatch` > 0.15 |
| flag `boundary` | core is fine, `mismatch` > 0.15 |
| flag `annotation_in_caption` | the transcript contains `[...]`, `(...)`, `>>` or music marks |
| pass | none of the above |

`no_media` means the video was missing and could not be fetched.

Most section videos had been deleted while this work was under way, so the validator has a `--refetch` option that repeats the fetcher's yt-dlp request for the same section and deletes the file after extracting audio. The training-set and bulk samples were scored that way. A third run used videos still on disk from a later fetch wave.

## Results

| Run | Clips scored | pass | flag | reject | no_media | median `trail_extra` |
|---|---|---|---|---|---|---|
| Converted training set (`comilla-yt-data` bulk-s0, bulk-s1, pilot; re-fetched) | 117 | 27 | 78 | 12 | 1 | 7 |
| Random sample of 130 from `work` and `work-b` (re-fetched) | 129 | 35 | 79 | 15 | 1 | 7 |
| Union of the two (29 clips in both) | 218 | 54 | 141 | 23 | | 7 |
| `work-c` and `work-d`, original files | 42 | 12 | 29 | 1 | 228 | 7 |

In the last row, `no_media` is manifest rows whose video was not on disk at run time; no refetch was requested. Its reject rate (1 of 42) is much lower than the others. The sample is small and from a different fetch wave, so treat 2 to 11% as the observed range.

Of the 29 clips scored in both refetch runs, 28 got the same ASR text and verdict.

Distribution over the 218 clips:

| Percentile | 25 | 50 | 75 | 90 | 95 |
|---|---|---|---|---|---|
| `mismatch` | 0.15 | 0.21 | 0.30 | 0.47 | 0.68 |
| `core_mismatch` | 0.02 | 0.05 | 0.12 | 0.33 | 0.57 |
| `trail_extra` (words) | 1 | 7 | 9 | 10 | 11 |

| `core_mismatch` band | 0 to 0.05 | 0.05 to 0.15 | 0.15 to 0.30 | 0.30 to 0.60 | 0.60 and up |
|---|---|---|---|---|---|
| Clips | 103 | 68 | 24 | 13 | 10 |

Verdict reasons over the 218: `boundary` 115, `partial_mismatch` 24, `annotation_in_caption` 9, `text_mismatch` 20, `no_speech` 3. A clip can have two flag reasons.

### Threshold evidence

Negative control: each caption scored against the audio of a different video. The lowest `core_mismatch` in any run was 0.79, so a completely wrong pairing cannot slip under 0.30. The hard cases are partly wrong captions. I read the pairs between 0.19 and 0.50 in the training set: below about 0.30 the caption was mostly right with a few wrong words; above it the captions were usually garbled, with some borderline cases that were mostly right.

This is one reader, one sample, no independent human transcripts and English only. The thresholds are a starting point. Spanish needs its own check, and digits are not spelled out there.

### Worst mismatches

| Clip id | `core_mismatch` | Caption says | ASR hears | Likely cause |
|---|---|---|---|---|
| `UCkKmeTinUEU27syZPKrzWQQ-y640-FIpxQs-1` | 1.00 | "But we haven't forgotten. We do everything for good reasons. It's an important part of the way we teach..." | "Ma zot zot isá isha isha." | audio is not the captioned English |
| `UCBB-x8oUqGdLlDq-fYCDz0A-AUcor3YuCN8-1` | 1.00 | "Hello friends!!! Today we will prepare some very tender coconut and banana blondies!" | nothing | on-screen captions, no narration |
| `UCTr9sCU3IyiFeHrbRgmBQwQ-DLJdonxFsSc-1` | 0.97 | "Seattle air command with moobot Ayaka video my position..." | "Thank you so much for watching the video." | caption track is noise |
| `UCCnEvIhfdvwk75t8h6QztUA-MDkpb1yHYLA-1` | 0.95 | "Chicago with a group of friends when we noticed a small cage sitting on the bar..." | "Ted and I had just lost a cat that was our party." | caption does not match this cut |
| `UCcdfZVRnoTcgrVmIf7Ed8ig-OooJV7p4oXY-1` | 0.91 | "romanization of suriname mid-range phone slate both ordinary..." | "Roman elevation as well, maintenance phones like a company budget..." | YouTube ASR failed on the speaker |
| `UCNg1XcTkcXRyqDl6aqFvYbQ-AxSCRlK79X0-1` | 0.55 | "Oh, hello everyone. I'm back behind the wheel and just wanted to, well, continue sharing stories..." | "Hi guys, I'm driving again today and I just wanted to uh kind of pick up with some more stories..." | rewritten captions, same meaning, different words |

The last row is why the check matters even for uploader captions: it reads well and would still teach a lip reader the wrong words.

## The fetcher cuts transcripts short

`windows_from_cues` groups cues into a span and pads it by 0.3 s. YouTube auto captions roll: each cue's duration overlaps the next cue's start. The span therefore ends where the last included cue stops being displayed, which is after the next line has started being spoken. That next line is in the audio and video, not in the transcript.

Evidence over the training set and bulk sample:

| | Clips | median `trail_extra` | share with 3 or more |
|---|---|---|---|
| Training set: an unincluded cue starts inside the window | 98 | 7.5 | 89% |
| Training set: none does | 19 | 1 | 16% |
| Bulk sample: an unincluded cue starts inside the window | 98 | 8 | 83% |
| Bulk sample: none does | 30 | 0 | 3% |

Original files from the later wave show the same median of 7, so re-fetching did not cause it. `crop_video.py` crops the whole section, so the crops carry the extra speech too.

Suggested fix (not made or tested here): before grouping, clamp each cue's end to the next cue's start, and do not add the trailing pad when the end was clamped. Then re-run this validator on a fresh batch and confirm `trail_extra` drops to near zero.

Existing clips can be repaired by re-fetching with corrected windows from the saved caption files. Cropping or training them as they are teaches CTC to ignore visible speech.

## Recommendation for the pipeline

1. Fix the window bug.
2. Run `asr_validate.py` on each fetch batch before cropping and before section videos are deleted.
3. Train on `pass`. Drop `reject`. Drop `partial_mismatch` and `annotation_in_caption` flags until someone reviews them. Treat `boundary` flags as truncated labels: repair them, do not train them.
4. Until the fix lands, this policy keeps only 54 of 218 clips (25%). After it, most `boundary` clips should pass, but that is a prediction.
5. Do not delete section videos while a validation job may still need them.

`dataset_manifest.py` does not read verdicts yet. Wiring that in is a follow-up.

## Throughput

| Path | Rate |
|---|---|
| ASR only, CPU, 4 threads, 246 clips on a loaded M4 (mean section about 14 s) | 28 clips/min |
| ASR only, later run of 42 clips | 52 clips/min |
| With `--refetch` (jittered 3 to 6 s sleep per clip) | about 4 clips/min |

Metal was not measured. It needs `--backend metal` under the `mps:gpu` lease.

## Running it

Build once, outside the transcribe.cpp checkout:

```bash
cmake -S <transcribe.cpp> -B <build> -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_BUILD_TESTS=OFF
cmake --build <build> -j 4 --target transcribe-cli
```

The binary and GGUF used here are in `/Volumes/Sandisk/agents/cache/comilla-asr/`, with the per-clip verdict files under `verdicts/`. Queue it like any batch job:

```bash
coordinate enqueue --cwd "$PWD" -- python3 tools/vsr_data/asr_validate.py WORK_DIR --out WORK_DIR/asr_verdicts.jsonl \
  --asr-bin .../transcribe-cli --model .../parakeet-tdt-0.6b-v3-Q8_0.gguf
```

## Provenance of ASR text

The ASR transcript is used to accept, flag or reject a pair. It is written to the verdict file and never into a manifest, so no training target comes from it.

Using ASR text as a training target (pseudo-labelling unlabeled video, section 1c of `2026-12-24-vsr-scaling-plan.md`) is a different use and needs its own entry in `docs/decisions.md`. Points for that decision:

- Parakeet is CC BY 4.0, so it would be the tolerated mixed case: attribution, plus a reason not to use a permissive teacher. Whisper is MIT, and the scaling plan reports that teacher choice made little difference. Whisper is the simpler default unless we measure a reason to prefer Parakeet.
- The teacher's license does not clear the video. Each unlabeled video still needs an accepted corpus row.
- The verdict file already has the shape a batch labeller needs: clip id, ASR text, segment timestamps and model file name. `transcribe-cli` batch output has no word timestamps, so word-level alignment would need a different path.

## What this does not catch

- A visible face that is not the speaker (voice-over, reaction footage, off-screen narrator).
- Dubbed audio in the same language that matches the captions but not the lips.
- Timing drift inside a clip when the words still match in order.
- Errors shared by YouTube's recognizer and Parakeet.

The first two need an audio-visual sync check.
