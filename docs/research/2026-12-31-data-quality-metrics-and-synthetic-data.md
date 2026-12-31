# Data quality metrics, audit trail and synthetic data for VSR training sets

Date: 2026-12-31. Desk research plus a reading of our own tools. No data was mined, labelled or trained for this note. Word error figures quoted from papers are on English benchmarks unless stated.

## Summary

- Every drop, from candidate ranking to the final dataset row, should leave one row in one ledger with a reason code. Today the harvest queue has that ledger, the SSL pool and the caption checker keep their own files, and drops made before a video reaches the queue are not recorded anywhere.
- Most quality checks can run on either language. The language-specific parts are text normalisation, caption cleanup and the choice of a speech recogniser for the language.
- Some checks can be backfilled on data we already hold without fetching anything. Others need the source video, which the SSL pool did not keep.
- Synthetic video is best used as real recorded speech animated onto faces, trained on first, with the final training stage and all test data real. One paper reports good results that way (arXiv 2303.17200).
- Parakeet Ultra (moondream/parakeet-ultra) covers 25 languages including Spanish and is faster on the publisher's benchmarks than the Parakeet v3 we use now. It is not yet in the provenance register.

## 1. What each tool records today

| Tool | Where decisions are recorded | Gaps |
|---|---|---|
| `harvest_queue.py` | `WORK/harvest.sqlite`, append-only `events` table with stage, outcome, reason and detail | Candidate ranking, caption windowing and dataset builds are not in the ledger (README) |
| `candidate_filter.py` | None | A video dropped here leaves no trace |
| `youtube_fetch.py` face prefilter | Ledger event when it runs inside the queue | Same check run by a lane script outside the queue is unrecorded |
| `asr_validate.py` | One row per clip: verdict, reasons, mismatch numbers, recogniser text and model name | Normalisation rules are English-oriented (fillers, spelled digits) |
| `ssl_pool.py` | `videos.jsonl` with counts per video and per-reason counts; clip rows in `pool_manifest.jsonl` with `face_coverage` | No row per dropped span. Face count and eye distance are not stored per clip. |
| Language ID on the pool | `lid.jsonl` and the quarantine folder in a work directory | The verdict is not copied into the dataset, so the dataset alone cannot show why a clip is absent |
| `stt_tree.py` | Keeps `pass` rows only; other verdicts stay in the verdict files | The dataset does not say how many clips were left out or why |
| `dataset_manifest.py` | `excluded[]` with a reason per clip | Good |

## 2. Checks to record from the next mining round

Each clip gets one row with the fields below and one decision: `keep`, `keep_train_only`, `quarantine` or `reject`, plus a reason code and the tool version that produced it.

### Language-invariant fields

| Group | Fields |
|---|---|
| Source | `video_id`, channel, licence, `provenance_id`, caption kind, candidate rank score |
| Language | Language ID verdict, model, score |
| Face | Faces visible in the span, face coverage, eye distance in pixels, head motion, shot change count |
| Speaker | Whether lip motion lines up with speech energy in the audio (active speaker check) |
| Audio | Fraction of the clip with speech, noise estimate, music present |
| Label | Source of the transcript, agreement score between the label and an independent recogniser |
| Crop | Crop width, blur score, frame count, duration |
| Overlap | Overlap in seconds with any labelled span from the same video |

### Language-specific steps

| Language | Step |
|---|---|
| es | Strip music and sound tags such as `[Música]`; keep accents and question marks; mark regional variants in the caption |
| en | Remove fillers, spell out digits (both already in `asr_validate.py`) |
| any | Use a recogniser that covers the language for the independent check |

### Rules for the ledger

- One SQLite file per wave, same schema as `harvest.sqlite`, written by every tool in the chain, including the candidate filter and the dataset build.
- Never delete a row. A clip re-admitted later gets a new row that cites the earlier one.
- Keep the media for every `quarantine` clip and for a random sample of `reject` clips, up to a fixed count per reason, so a decision can be reviewed later without a refetch.
- Write a `quality-report.json` next to each dataset with counts per stage, outcome and reason, and the tool commit.
- Sidecar files for backfilled checks never edit the original rows.

## 3. Backfilling the data we already hold

| Check | Possible without fetching | Needs |
|---|---|---|
| Language ID verdict copied into the pool dataset | Yes | Copy from the work directory `lid.jsonl` |
| Transcript for each pool clip | Yes | Run the recogniser on the stored wav |
| YouTube captions for mined videos | Yes, small fetch | Caption track only, no video download (the `ssl_pool.py transcripts` command on the wave 14 branch) |
| Label against recogniser agreement | Yes for the Spanish trees (verdict files exist) | Nothing new |
| Active speaker check | Yes | New tool: compare lip motion in the stored crops with speech energy in the stored wav |
| Faces per span, eye distance | No | The pool kept only 96x96 crops; the source video is gone |
| Blur score, frame count | Yes | Computed from stored crops |

Cost: the offline checks need CPU time only. The caption fetch touches YouTube for about 100 videos and should wait for the go-ahead, since fetching is on hold.

## 4. Techniques from the papers worth reusing

Licensing is ignored here on purpose. Code licences were not checked; check before reuse.

| Paper | Idea | What we would take |
|---|---|---|
| SynthVSR, arXiv 2303.17200 | Train a lip animation model with a lip-reading loss, animate real transcribed speech onto face photos, pretrain on it, then fine-tune on real video | Synthetic data as a first stage. With 30 h real and 3,652 h synthetic it reached 43.3% word error; with 438 h real, 36.7% fell to 27.9% |
| SynthVSR ablations | Variety of face sources and amount of speech audio both matter; speech from a text-to-speech model also helps (36.7% to 32.9%) | Use many faces; text-to-speech speech is a fallback when real audio is short |
| "Lip Readers Are Good Teachers but Blind Critics", arXiv 2612.05183 | Score generated video with a lip reader's likelihood of the script; add a term for drifting from the stock model, a temporal term and a reconstruction term | The same terms as accept tests for synthetic clips. Lip readers miss flicker, so pair them with a motion check |
| Same paper | Use a second lip reader from another model family as a judge, calibrate on real clips, retire test sentences after one use | Our evaluation protocol for synthetic data |
| LipGen, arXiv 2501.04204 | Synthetic lip video to add variety; an auxiliary viseme classification task | Optional auxiliary loss |
| Whisper automatic labels, arXiv 2309.08535 | Recogniser used for language ID and labels on unlabelled video; reports results near human labels for Spanish and three other languages | Our labelling route for the pool |
| mWhisper-Flamingo, arXiv 2502.01547 | Train with audio plus video and with each alone | Train on audio plus video, keep video-only inputs in the mix |
| GLip, arXiv 2509.16031 | First align visual features to audio speech units, then learn the fine mapping | Two-stage curriculum if scratch training stays unstable |
| Discrete visual speech units, arXiv 2401.09802 | Pretrain on discrete units instead of frames | Cheaper pretraining, later |

## 5. Synthetic data: current approach and changes

### Current approach

The generator audit (`2026-12-22-lipsync-generator-audit.md`) found no pretrained talking-head generator we may use. The surviving path is video we own, plus CC0 recorded speech, plus a permissively licensed generator (MuseTalk code MIT, LatentSync and IP_LAP code Apache-2.0) retrained on the owned video. It was deferred behind real data.

### Proposed changes

1. Provenance per synthetic clip: generator name, commit and weights hash; identity source and consent reference; audio source and licence; text source; `label_source: synthetic`.
2. Accept or reject each synthetic clip with these checks:
   - A recogniser run on the clip's audio returns the script text within a threshold.
   - Exactly one face is found and the mouth opens and closes more than a floor value across the clip.
   - Frame-to-frame change stays inside bounds, to catch flicker.
   - Lip motion lines up with speech energy.
   - Once a lip reader of ours works, its score for the script. Research-only readers may be used as a measurement only if the register decision allows it.
   - A person views a random sample from every batch.
3. Mix: synthetic first, real last. Test and validation sets stay real. Start at no more than 8 parts synthetic to 1 real, the lower of the two ratios in SynthVSR, and watch validation error on real data when raising it.
4. Preferred form: real recorded speech with transcripts, animated onto faces we may use. Keep mismatched audio and video out of the set.
5. Storage: keep the 96x96 crops and the audio. Full-size generated frames are not stored.

## 6. Transcription model

| Model | Licence | Languages | Publisher's figures |
|---|---|---|---|
| `nvidia/parakeet-tdt-0.6b-v3` (in use, registered) | CC BY 4.0 | See register row | Open ASR average 6.26%, FLEURS Spanish 3.12% |
| `moondream/parakeet-ultra` | CC BY 4.0 | 25, including es | Open ASR average 5.80%, FLEURS Spanish 2.72%; faster in the publisher's test |
| `handy-computer/parakeet-ultra-gguf` | CC BY 4.0 | 25 | Q8_0 FLEURS Spanish 3.06% |

- The figures are the publishers' own and were not reproduced here.
- The Parakeet Ultra card does not mention language identification. Keep the separate language ID step (Whisper tiny, registered for that use only).
- Parakeet Ultra is not in the register. It needs a row before use, with the GGUF hash recorded.

## 7. Open questions

- Which reason codes and thresholds become the standard. Propose a first set in the implementation PR.
- Whether a research-only lip reader may be used to measure synthetic clips.
- Whether caption validation for Spanish should move to Parakeet Ultra, and what agreement threshold replaces the English-tuned 0.30.

## 8. Linking clips to their sources

### What is stored now

- Pool clip rows carry `video_id`, `section` (start and end seconds in the source video), `speaker_id` (the channel id), `license` and `provenance_id`.
- Labelled trees keep `video_id`, source batches, caption kind and a sha256 of each clip in `dataset-manifest.json`. The auto_avsr label files carry the same id inside the file name.
- Harvest work directories keep the yt-dlp metadata file for some videos (title, channel, duration, upload date, format id). The wave 13 lane B directory has 94. The Spanish pool work directory has none.

So each clip names its source. What is missing is enough information to fetch the same bytes again or to tell that the source changed.

### Fields to add to every clip row

| Field | Why |
|---|---|
| Source URL and site | Rebuild the link without guessing |
| Retrieval time (UTC) and fetch tool commit | Shows which code produced the clip |
| Source duration, upload date, channel name | From the yt-dlp metadata file |
| Source fingerprint: sha256 of the downloaded section, or the format id and byte size if the section is not kept | Detects a changed or replaced source |
| Caption track language, kind (manual or automatic) and a hash of the track text | Ties the label to one version of the captions |
| Candidate rank score at selection time | Restores the ranking that chose the video |
| Ledger row ids for every decision on the clip | One lookup from clip to its history |
| sha256 of the crop and of the audio file | Detects corruption |

Source video bytes are not kept; at 0.34 GB per hour of crops the full sources would not fit. The fingerprint is the substitute.

### Backfill

- Retrieval time, channel, duration and upload date: recover from the yt-dlp metadata files where they exist, otherwise from one metadata-only yt-dlp call per video (no download) once fetching resumes.
- sha256 of crops and audio: computed from stored files, offline.
- Source fingerprint: not recoverable for existing clips. Mark those rows `source_fingerprint: unavailable`.
- Caption track hash: needs the caption fetch, which is on hold.

## 9. Storage formats

Measured on 12 random pool clips (about two minutes of video) with ffmpeg. Figures per hour of video.

| Format | Video | Audio | Total | Note |
|---|---|---|---|---|
| Current: H.264 `yuvj420p` 96x96 plus 16 kHz PCM wav | 250 MB | 115 MB | 365 MB | Decoded output used for all comparisons below |
| H.264 lossless, grayscale, plus FLAC | 263 MB | 77 MB | 340 MB | 7% smaller, exact |
| H.264 quality 20, grayscale, plus FLAC | 18 MB | 77 MB | 95 MB | 74% smaller, 39.7 dB against the current file |
| H.264 quality 28, grayscale, plus FLAC | 8 MB | 77 MB | 85 MB | 34.8 dB against the current file |
| H.264 quality 20, grayscale, plus Opus 24 kbit/s | 18 MB | 11 MB | 29 MB | 92% smaller |

- Lossless codecs do not save space here. The crops are small and noisy, so lossless H.264 is slightly larger than the current files and FFV1 is larger still (312 MB per hour).
- zstd at its highest level on a lossless clip changed the size by under 0.1%. Archiving already compressed video saves nothing.
- FLAC saves a third of the audio. Opus saves 90% and is lossy.
- The effect of the lossy video setting on training is untested. A paired run on the same clips is needed before adopting it for the training set.
- The sample is small. Repeat on an hour of clips before deciding.

### Proposal

1. New clips: encode video once as grayscale H.264 at quality 20 and audio as FLAC. Store the sha256 of both. Expected 95 MB per hour, so 400 h is about 38 GB instead of 146 GB.
2. Existing clips: re-encode in place only after the paired training test, keeping the originals until then.
3. Transfer to cloud training: pack each dataset into one tar file compressed at zstd level 1. This saves no space but turns about 100,000 small files into one, which uploads faster and extracts on the GPU host.
4. Keep FFV1 and other lossless containers out of the pipeline: the training loader reads H.264 in mp4.

### H.264 against H.265, and higher quality settings

Measured on 24 more random pool clips (about 5.5 minutes) with ffmpeg `veryfast` presets. Similarity is PSNR of the decoded re-encode against the current file, averaged over 6 clips; higher means closer to what training reads today.

| Setting | MB per hour | PSNR (dB) |
|---|---|---|
| x264 quality 16, grayscale | 25.1 | 43.8 |
| x264 quality 18, grayscale | 19.6 | 42.7 |
| x264 quality 20, grayscale | 15.4 | 41.5 |
| x265 quality 18 | 20.1 | 43.7 |
| x265 quality 22 | 13.3 | 41.5 |
| x265 quality 26 | 9.4 | 39.4 |
| x265 lossless | 236.7 | exact |

- At equal similarity H.265 is 13% to 20% smaller than H.264 (20.1 against 25.1 MB per hour near 43.8 dB, 13.3 against 15.4 near 41.5 dB).
- Video is the smaller half of the file once audio is FLAC (77 MB per hour), so the codec choice moves the total by 2 to 5 MB per hour.
- H.265 has no grayscale mode in x265, so the chroma planes are stored as flat grey and still count in the figures above.
- Decode speed was the same for all settings (40 to 49 times real time). Training decoders must be checked for H.265 before use.
- The `slow` preset gives better similarity at almost the same size (x264 quality 20: 16.0 MB per hour at 42.8 dB against 15.4 at 41.5 dB) and takes about 1.5 times longer to encode.

Revised proposal: x264 quality 18, grayscale, with FLAC audio, about 97 MB per hour. H.265 is optional and saves about 4 MB per hour at this quality.

### AV1 and VP9, plus the audio side

Video measured on 24 clips (about 5.5 minutes), `veryfast`-equivalent presets, PSNR against the current file on 6 clips. Audio measured by running Parakeet Ultra Q8_0 on 40 pool clips: the wav output against the same audio encoded to Opus and decoded back to 16 kHz wav (the recogniser only reads wav). The score is the share of words that changed.

| Variant | MB per hour | Similarity |
|---|---|---|
| AV1 (SVT, quality 30) | 15.3 | 43.0 dB mean |
| AV1 (SVT, quality 44) | 8.0 | 38.5 dB mean |
| VP9 quality 30 | 37.5 | 42.4 dB mean |
| VP9 quality 44 | 14.5 | 38.3 dB mean |
| Opus 48 kbit/s | 11 | 2.8% of words changed in the transcript |
| Opus 32 kbit/s | 8 | 4.8% |
| Opus 24 kbit/s | 6 | 6.4% |
| Opus 16 kbit/s | 4 | 6.9% |
| FLAC (reference is identical to wav) | 77 | 0% |

- AV1 at quality 30 is the smallest codec at the 43 dB level: 15.3 MB per hour against 19.6 for H.264 at 42.7 dB and 20.1 for H.265 at 43.7 dB.
- VP9 is clearly worse (37.5 MB per hour at the same similarity).
- AV2 is not in this ffmpeg build, so it was not tested.
- Lossy audio measurably changes what the recogniser hears: up to 6.9% of words at the smallest bitrates, 2.8% at 48 kbit/s. Only 40 clips were scored, so the tail could be worse.
- All codecs decoded at 40 to 60 times real time in this test; loading is not a bottleneck at our training rate.

### How to measure compression effects on output quality

Until a non-degenerate model exists, training cannot provide a signal, so use inference-time proxies:

1. Video variants through a lip-reading model on English clips, comparing its word error or script likelihood on each variant against the lossless version. A research-only reader is a measurement only, not part of any training.
2. Audio variants through Parakeet Ultra, as done here. The 2.8% figure at 48 kbit/s is already a bound on label quality.
3. If a training-based signal is wanted later, the same variants can go through a short fine-tune once a model is producing real output.

These proxies answer "does the input survive the codec", not "does training on it work". The first is the storage question.
