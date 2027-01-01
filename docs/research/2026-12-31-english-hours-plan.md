# English hours plan: 50 / 100 / 200 / 300 / 400 and when Apache weights run

Date: 2026-12-31. Follows the scaling evidence in `2026-12-24-vsr-scaling-plan.md`, the 2026-12-31 license rule (`~/rules/licensing.md`), storage measurements in `2026-12-31-data-quality-metrics-and-synthetic-data.md`, and fingerprinting in that same note §8.

The English base model is the product. Spanish harvests stay a later fine-tune.

## What the hour numbers mean

The 50 / 100 / 200 / 300 / 400 ladder is **unique English crop hours after the face gate**, with aligned 16 kHz audio. It is the SSL / pretrain / mix pool, not 400 h of open-vocabulary labeled scratch.

Count a clip once, keyed by crop sha256 (and `video_id`+`section` until sha256 is backfilled). Overlapping labeled and unlabeled spans from the same video count once; `ssl_pool.summary` already tracks `gained_hours`.

Keep three running totals, never one fused number:

| Band | What is in it | Why it exists |
| --- | --- | --- |
| **Pool** (the ladder) | SSL unlabeled + open-vocab labeled + GRID/AMI effective + later synth | 50–400 h SSL / mix |
| **Open-vocab labeled** | YouTube-Commons / IA captions or ASR-validated text; not GRID grammar | Fine-tune target ~30 h, then keep growing |
| **Bootstrap labeled** | GRID, Lombard GRID, AMI after face filter | Hours and visemes; hold out eval speakers s1/s2/s4/s29; cap GRID share of any labeled batch |

GRID WER is not an open-vocab claim. GRID still counts toward **Pool** and **Bootstrap labeled**.

On disk today (sddhub, 2026-12-31):

- Pool: 10.86 h English SSL (3,437 clips, 189 videos, all with wav) + 1.53 h labeled v4. GRID/AMI training crops not ingested. **Pool ≈ 12.4 h** if v4 does not overlap the pool (verify by `video_id`+`section` before adding).
- Open-vocab labeled: 1.53 h.
- Bootstrap labeled: eval GRID subset only, not the ~28 h corpus.

## Milestone gates (Pool hours)

Each gate is a harvest freeze + a `hours-en.json` rewrite + one training or data action. Do not wait for 400 h to train.

| Pool h | Harvest / data | Training |
| --- | --- | --- |
| **now (~12 h)** | Fingerprint backfill, English used-id index, GRID then AMI ingest, AV1+FLAC on **new** crops | Smoke: load one MIT/Apache VSR init (RecoVox Apache or `enactic/japanese-avhubert-*`) through the existing frontend or as a teacher-probe. No long run. |
| **50 h** | First unlabeled English wave (YouTube-Commons + IA `gov.*` leftover spans + PeerTube). Captions kept when they exist. Drop ledger on. | SSL-RAVEN pilot on auto_avsr Conformer (`ssl_raven.py`), Apache init if it loads, else scratch SSL. ~30–50 epochs, audio required. |
| **100 h** | Same sources, more waves. Caption-only backfill on already-mined videos. | Continue SSL. First **Apache** talking-head batch if a weight card is MIT/Apache (FantasyTalking/Wan, EchoMimic, LivePortrait after InsightFace swap). Mix ≤ 8:1 synth:real. Eval stays real. |
| **200 h** | Pseudo-label unlabeled pool (Whisper MIT or Parakeet CC-BY teacher, register row first). | Fine-tune SSL encoder on open-vocab labeled (whatever labeled hours we have, even if < 30). Score `vsr-youtube-test`, not GRID, for the open-vocab number. |
| **300 h** | Keep mining. Raise synth mix only if real val WER did not rise at 100–200. | Second SSL pass or self-training on pseudo-labels. |
| **400 h** | Freeze a dated pool snapshot. | Main SSL then fine-tune. Open-vocab labeled should be in the 20–50 h band by then if fetch ran in parallel; if not, still train, then keep labeling. |

Research-only auto_avsr LRS3 weights: optional **calibration** fine-tune around ~20 h open-vocab labeled. Never a shipping init, never a distillation teacher.

## When MIT/Apache released weights run

Rule: if the checkpoint files are MIT/Apache/BSD/ISC, they are allowed. Run them when they unblock a gate, not as a hobby.

1. **VSR init (now, cheap).** RecoVox Apache LRS3 and/or Japanese AV-HuBERT Apache. Purpose: a non-random encoder before 50 h SSL. If load/shape fails, skip and SSL from scratch at 50 h. Do not block harvest on this.
2. **ASR teacher (any unlabeled wave).** Whisper (MIT) or registered Parakeet for captions and pseudo-labels. Text is a label, not eval GT unless `caption_kind` is manual.
3. **Talking-head generator (from 100 h Pool, or earlier if GRID identities are ingested).** Use the Apache/MIT **weight card**. LatentSync published weights stay out (OpenRAIL++). InsightFace NC stays out; swap it. Provenance per synth clip: generator name, commit, weights hash, identity, audio source.
4. **Kokoro-82M (Apache)** as driving audio when Common Voice is thin.

Do not run Hunyuan, OpenRAIL++, NC, or commercial lip-sync APIs.

## Fetch contract for the next wave

Work dirs on `/Volumes/sddhub/agents/tmp/vsr-en-*`. New media: AV1 (SVT q30) + FLAC for storage; decode to 96×96 gray + 16 kHz PCM at train time until the loader is proven on AV1.

Every clip row: `video_id`, `section`, source URL, retrieval UTC, fetch commit, caption_kind + caption hash if any, crop sha256, wav/flac sha256, **source fingerprint** (section sha256 or format_id+size) before the section is deleted.

Drops: one append-only ledger (`harvest.sqlite` on `espetro/data-quality-metrics`, or `fetch_report.jsonl` + `skipped.jsonl` until that lands), reason code, never delete a row.

Skip set: union of English SSL `video_id`s, v4, all English `fetch_report.jsonl` on sddhub (including skipped/failed). Re-mine a video only for leftover spans.

Transcripts: keep caption text even on SSL rows. PeerTube gets ASR after download.

## How we track the ladder

One file, regenerated, not hand-edited: `/Volumes/sddhub/agents/comilla-datasets/hours-en.json`.

```json
{
  "as_of": "ISO-8601",
  "commit": "harvest or repo commit",
  "pool_hours": 0,
  "openvocab_labeled_hours": 0,
  "bootstrap_labeled_hours": 0,
  "synth_hours": 0,
  "unlabeled_hours": 0,
  "videos": 0,
  "clips": 0,
  "milestones": {"50": false, "100": false, "200": false, "300": false, "400": false},
  "by_source": {"youtube-commons": 0, "grid": 0, "ami": 0, "archive-gov": 0, "peertube": 0, "synth": 0}
}
```

`pool_hours` = unique crop hours with audio. `milestones[N]` is true iff `pool_hours >= N`.

Inputs: `comilla-ssl-pool/pool_manifest.jsonl`, labeled `dataset-manifest.json` trees (English only), GRID/AMI manifests once ingested, synth manifests with `label_source: synthetic`. Dedup by crop sha256 when present, else `video_id`+`section`.

Until a `hours_en.py` tool exists, regenerate with a one-shot script after each wave and paste the totals into this file. After each wave also write `quality-report.json` next to the wave dir (counts per stage and reason).

## Order of work (do in this order)

1. Backfill crop/wav sha256 sidecar on the English SSL pool and v4. Mark `source_fingerprint: unavailable` on old rows.
2. Build the English used-id index from pool + v4 + `tmp/comilla-yt-*` + `tmp/vsr-prefilter` fetch reports.
3. Write the first `hours-en.json`.
4. Ingest GRID (minus eval speakers) then AMI through `crop_video.py`; recount. That jump is mostly bootstrap labeled, still Pool hours.
5. Smoke-load one Apache VSR init.
6. Start unlabeled English harvest with the fetch contract above (AV1+FLAC, captions, ledger).
7. At 50 / 100 / 200 / 300 / 400, freeze and run the training column in the gate table.

Harvest is the critical path. Apache weights are accelerators at the gates, not a substitute for hours.

## State as of 2027-01-01 evening CET

Steps 1-5 are done. Step 6 (unlabeled harvest) is running as wave 8.

Done:

- Fingerprint sidecar on the SSL pool (20,042 clips, crop + audio sha256) and on v4 (460 clips). Old rows carry `source_fingerprint: unavailable`.
- English used-id index: 5,490 ids, covers pool + v4 + all fetch reports.
- GRID ingested (28,950 clips, 24.0 h) with s1/s2/s4/s29 held out; AMI ingested (1,363 clips, 1.8 h).
- Apache VSR smoke loaded RecoVox/autoavsr-lrs3-checkpoint (apache-2.0, 767 tensors).
- 50 h gate: SSL-RAVEN pilot ran (freeze-50h-20270101T052411Z, exp-ssl-raven-s1).

Fixed this session:

- `hours_en.py` counted the SSL pool and v4 labeled tree as additive even where both cover the same audio. It now subtracts the shared labeled spans (section-level) from the unlabeled side before summing the pool. Pool dropped from a double-counted 89.6 h to a true 88.3 h.
- `sha256_file` returned `bytes.hex()` and raised on every file; now `hexdigest()`.
- `hours_en.py` now folds each wave's `skipped.jsonl` into the append-only `english-drop-ledger.jsonl` and writes the v4 fingerprint sidecar.
- `ssl_pool.py` dropped videos whose only stream was above 480p or separate av; added `bv[height<=480]+ba` and `bv+ba` fallbacks to the format selector.
- `ssl_pool.py` restored the cookie-hint botcheck patterns (safe now that `UNAVAILABLE_FETCH` is checked first, so private videos stay terminal-unavailable, not a lane threat).

Running:

- Wave 8 (`vsr-en-ssl-w8`), two seats sharded 0/2 and 1/2 over 500 fresh candidates from `ranked-rest3-a.jsonl`. AV1+FLAC crops, captions kept, drop ledger on.

Next:

- Keep wave 8 to its 500-video budget, then wave 9 from the remaining ~2,800 unused ids in `ranked-rest3`.
- At 100 h: first Apache talking-head batch (weight card MIT/Apache), mix <= 8:1 synth:real.

## State as of 2027-01-01 20:55 CET

Steps 1-5 are done. Step 6 (unlabeled harvest) is running on four local seats, one remote seat group and the archive.org lane.

Totals (`hours-en.json`, as of 19:53Z):

| Band | Hours |
| --- | --- |
| Pool | 97.61 |
| Unlabeled SSL, unique | 69.89 |
| Open-vocab labeled (v4 1.53 + archive.gov 0.03) | 1.56 |
| Bootstrap labeled (GRID 24.04 + AMI 1.76) | 25.81 |
| PeerTube SSL staging | 0.35 |
| Synth | 0 |

Milestones: 50 h reached, 100 h is 2.4 h away at the current crop rate. 1,280 pool videos touched, fetch failures are rare, so the lane is not under a bot check.

Done this session:

- Captions are on the SSL rows. All 931 pool videos carry a corpus transcript, and `ssl_captions.py attach` copied `caption_kind` and `caption_sha256` onto every pool manifest row under the pool lock. The fetch contract's "caption_kind + caption hash if any" now holds for the unlabeled pool, and the 200 h pseudo-label stage has text for every row.
- New `tools/vsr_data/ssl_captions.py`. `corpus` rebuilds the corpus-transcript sidecar from the candidate files (the transcript is already there, so it costs the mining lane no request). `fetch` pulls the English track subs-only into its own sidecar (`captions-youtube.jsonl`) and stops the lane on a bot check instead of retrying into a block. `attach` copies caption metadata onto the pool rows.
- `hours_en.py` counts the PeerTube staging pools and the archive.org gov crops, which were on disk but not in the totals.
- `hours_en.py` no longer dies on the half-written last line of a live pool manifest, reuses an unchanged audio digest instead of re-hashing every FLAC, and reports `captioned_videos` and `captioned_hours`.

Running:

- Wave 8 (`vsr-en-ssl-w8`) and wave 9 (`vsr-en-ssl-w9`), two coordinate seats each, AV1 (SVT) + FLAC crops, drop ledger on. The seats re-run `hours_en.py` and report to `bot:marc` when they finish.
- Wave 10 on kinosmac-pro (`vsr-en-ssl-w10-pro`, VPN exit) with a large candidate file.
- The archive.org lane (`vsr-ia-realmedia`) is fetching three public-domain `gov.house.*` hearings with their transcripts. The fetch was started outside the queue, so a coordinate job (1325) waits for it and then runs the crop wave on the same work dir.

Next:

- The 100 h gate: first Apache talking-head batch (weight card MIT/Apache), mix <= 8:1 synth:real.
- The gov.* hearings are wide shots and the face gate drops most sections, so archive.org adds hours slowly. The ladder moves on the YouTube-Commons SSL waves.
- Two Orca sessions on this machine are running the same "continue the English hours pipeline" prompt, in the same worktree. Only one should own the pool writes at a time.

## 100 h gate, crossed 2027-01-01 20:13Z

The pool crossed 100 h at 20:13Z with the harvest still running.

- Freeze: `freeze-100h-20270101T201304Z` with the `hours-en.json` of that moment and `labels/ssl_train.csv` (23,922 clips). The same label list went into the pool, because the training run reads the pool as its data root.
- Training: the SSL-RAVEN session (120 min, MPS, `ssl-raven-100h-s2`) is queued on the `mps:gpu` slot, the same shape as the 50 h run. It was still on epoch 0 when the gate was crossed.
- Totals at the gate: 101.32 h pool, 73.60 h unlabeled SSL (unique), 1.56 h open-vocab labeled, 25.81 h bootstrap labeled, 0.35 h PeerTube staging, 0.03 h archive.gov.
- Captions: every pool video has a transcript (952 of 952) and every pool row carries `caption_kind`, the caption hash and a path to its text. The 200 h pseudo-label stage has its input.
- Next gate, 200 h: pseudo-label the unlabeled pool. The corpus transcripts have no cue timings, so a clip's text still needs aligning (ASR against the corpus transcript), which is what `asr_validate.py` does for the v4 tree.
- The first Apache talking-head batch is still not runnable: no talking-head generator is in the repo, so the weight card and the generation pipeline have to come first.
