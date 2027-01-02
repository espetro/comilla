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
| **50 h** | First unlabeled English wave (YouTube-Commons + IA `gov.*` leftover spans + PeerTube). Captions kept when they exist. Drop ledger on. Kick the small GRID-identity talking-head batch (`2027-01-01-small-talking-head-batch.md`): ~1 h accepted crops, mix << 8:1, hold-outs out. | SSL-RAVEN pilot on auto_avsr Conformer (`ssl_raven.py`), Apache init if it loads, else scratch SSL. ~30–50 epochs, audio required. Synth stays out of this run until the 20-clip smoke passes. |
| **100 h** | Same sources, more waves. Caption-only backfill on already-mined videos. | Continue SSL. Scale talking-head only if the 50 h smoke passed (same generators; mix still ≤ 8:1). Eval stays real. |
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

## Status 2027-01-02 03:00 CET

Pool 119.14 h. Milestones 50 and 100 are reached, 200 / 300 / 400 are open. SSL unlabeled is 92.75 h (91.42 h unique by crop sha256) over 1108 YouTube-Commons videos. Bootstrap labeled is 25.81 h (GRID 24.04 h over 28950 clips from 29 train speakers, AMI 1.76 h over 1363 clips). The eval hold-out speakers s1, s2, s4 and s29 do not appear in the GRID manifest. Open-vocab labeled is 1.56 h, synth is 0 h.

Steps 1 to 6 of the order of work are done: the fingerprint sidecar (`comilla-ssl-pool/fingerprint.jsonl`, crop and audio sha256, `source_fingerprint: unavailable` on old rows), the English used-id index (`english-used-ids.jsonl`, 5780 ids), `hours-en.json` regenerated every 30 minutes by the seat supervisor, GRID then AMI ingest, the Apache VSR smoke (RecoVox `autoavsr-lrs3-checkpoint`, Apache-2.0, `status: loaded`), and the unlabeled harvest with AV1+FLAC media, captions kept (1095 captioned videos, 89.06 h) and an append-only drop ledger (1264 rows). Every pool row was checked for media and audio on disk: 30134 of 30134 rows have both.

The harvest runs three seats now: local `w9-1` (continuous since 2027-01-01 20:04), local `w8-0` (coordinate job 1381) and one offload seat on kinosmac-pro (coordinate job 11 on that host, `comilla-offload/ssl-en/pro-supervisor.sh`, which restarts the seat after a 90 minute cooldown when YouTube refuses the exit address). The offload pool is pulled and merged into the shared pool every 15 minutes by `/Volumes/sddhub/agents/tmp/vsync/pull-pro-pool.sh`, which recounts afterwards. The local seat supervisor adds seats up to four when the box has 4 GiB available and under 4.5 GiB swap. At 03:00 the box sat at 17 GiB swap, so only two local seats ran. Rate was 3.1 pool h per wall hour over the previous 30 minutes, which puts 200 h about 26 hours out.

Step 7 at the 100 h gate is partly open: the SSL continuation `run-train-s4.sh` (job 1363) is queued behind the `mps:gpu` slot, which the `vsr-synth-spike` job 1366 holds.
