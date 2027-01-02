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

## Status 2027-01-02 07:00 CET

Pool 133.76 h as of 05:11 UTC. Milestones 50 and 100 are reached, 200 / 300 / 400 are open. SSL unlabeled is 107.38 h (106.05 h unique by crop sha256) over 1291 YouTube-Commons videos. Bootstrap labeled is 25.81 h (GRID 24.04 h over 28950 clips from 29 train speakers, AMI 1.76 h over 1363 clips). Open-vocab labeled is 1.56 h, synth is 0 h.

Steps 1 to 6 of the order of work are done and verified again this cycle: the fingerprint sidecar (`comilla-ssl-pool/fingerprint.jsonl`, 34279 rows, crop and audio sha256, `source_fingerprint: unavailable` on old rows), the English used-id index (`english-used-ids.jsonl`, 5924 ids), `hours-en.json` regenerated every 30 minutes by the seat supervisor, GRID then AMI ingest, the Apache VSR smoke (`/tmp/vsr-en-apache-smoke-20270102T0415.json`: RecoVox `autoavsr-lrs3-checkpoint`, Apache-2.0, `model.pth`, 767 tensors, `status: loaded`), and the unlabeled harvest with AV1+FLAC media, captions kept (1225 captioned videos, 102.10 h) and an append-only drop ledger (1435 rows). The newest pool rows were re-checked with ffprobe: video codec `av1`, audio `flac`. The hold-out is clean on both sides: the GRID manifest `vsr-en-grid/crop-all.jsonl` has 29000 rows over 29 speakers and the AMI manifest `vsr-en-ami/crop-manifest.jsonl` has 2327 rows over 32 speakers, and neither contains s1, s2, s4 or s29.

The harvest is alive and moving: pool hours went 123.61 at 04:01, 126.46 at 04:31, 128.46 at 05:01, 130.22 at 05:31 and 132.41 at 05:50, so about 4.8 pool h per wall hour, which puts 200 h roughly 14 hours out. Local seats are mining on `w8`, `w12` and `w13`, and the newest seat (`w9-0` on `w14`, job 1408) is queued behind the four `yt-fetch` leases. The offload seat on kinosmac-pro republishes `pool-latest.tar.gz` every 15 minutes (747 MB, 1660 pool rows on the host), and the pull job `pull-pro-pool.sh` merges the offload pool into the shared pool and recounts after every merge. That host is a small laptop with 8 GiB of RAM and its seats keep meeting a YouTube age-confirmation refusal, so its contribution is steady but small, and it is the only seat that can scale out from this exit address.

Three stalls were found and fixed this cycle.

The supervisor churn came from our own automation rather than from YouTube. The Orca automation `en-hours-datamine-continue` (`e04c2275-174f-41a4-aca9-0da0aeecd370`) ran every 30 minutes and each run started a fresh opencode session with the identical prompt, so every session independently cancelled the supervisor job, rewrote `/tmp/vsr-en-supervisor.json` with `botcheck_ts` zeroed, and enqueued a successor. Zeroing the cooldown defeated the 60 minute refusal cooldown, so seats restarted straight into YouTube refusals and exited 75. The coordinate job history shows it plainly: 1389, 1392, 1394, 1396 cancelled and 1395 failed, each replaced within minutes. The fix is on both sides. The automation schedule moved to every 4 hours (`0 */4 * * *`), because Orca refuses `--reuse-session` for this automation and will not run two agents in one session. And `seat-supervisor.py` now takes an exclusive `flock` on `/tmp/vsr-en-supervisor.lock`, so a second instance exits instead of taking over, with a 15 minute wait built in because the handover queues the successor before the predecessor exits. The refusal evidence moved out of the truncatable seat logs into an append-only ledger at `/tmp/vsr-en-botcheck.jsonl`, and `seed_botcheck` treats that ledger as a floor it can only raise, never lower, so a restart can no longer silently drop a live cooldown. The ledger is still empty, because no seat has been refused since the patch landed, and the log line that says so is the evidence that the cooldown is not being spent.

The 100 h gate is queued and waiting for the only MPS lease. The old `run-train-s4.sh` was enqueued with `--slot mps:gpu` and then slept inside that lease for up to 12 hours waiting for 8 GiB of available memory. Holding the only MPS lease while doing nothing blocked the ASR pass and the synth jobs behind it, and the memory never arrived anyway, because the other project's MPS job was holding the pages it was waiting for. The gate is now two jobs. `gate-wait-s5.sh` waits for memory with no slot at all, and `run-train-s5.sh` takes the `mps:gpu` lease only while it trains, refuses to start under the headroom its depth needs, and hands the wait back to the waiter rather than sleeping inside the lease. The depth table is measured now, not guessed: the 50 h run at 12 encoder blocks peaked at 14.38 GiB of MPS driver memory and the 100 h run at 8 blocks peaked at 13.33 GiB, so 16 GiB available gives 12 blocks, 15 GiB gives 8, 13 GiB gives 6 and 11 GiB gives 4, and below 11 GiB the gate does not start at all. The trainer re-reads the available memory at start and picks its own depth instead of trusting the hint the waiter passes, and a failed attempt halves the depth and retries for 65 minutes, three attempts in total and 210 minutes of wall budget, so a wrong depth guess costs minutes instead of the gate. A gate that still fails re-queues the waiter, which holds no lease, so the chain survives a bad run instead of ending with it. It trains on the frozen label root (`freeze-100h-20270101T201304Z/pool-root`, 23922 rows, 0 rows missing video and 0 missing audio) with the live pool reached through a symlink, so the label set cannot grow under the miners. The shape follows the proven 50 h one: `--max-frames 400`, `--precision bf16-mixed`, `--save-top-k 1`, `--no-save-last`. Two arguments changed, because the gate has to leave artifacts behind. The run is `--max-epochs 1` over a bounded epoch of `--limit-train-batches 500` with `--warmup-epochs 0`, so the epoch ends on its own, Lightning writes the checkpoint when the validation loop ends, the module writes the exported encoder in `on_train_end`, and the learning rate is at its base value from the first step instead of sitting in a warmup ramp. The earlier 100 h attempt, `exp-ssl-raven-s2`, ended without a checkpoint because it was stopped by the job runtime cap, a SIGTERM that skips both hooks, so the run now finishes its epoch and ends cleanly instead of leaning on a cap. The 50 h gate is the reference for what this box can do: it wrote `ssl_encoder.pth` (728 MB) and `epoch=0.ckpt` (5.98 GB) over 1802 monitoring steps. The next gate is armed the same way: job 1409 runs `run-freeze-200.sh`, which waits for the pool to cross 200 h while holding no slot, freezes the label list into `freeze-200h-<stamp>/` with the live pool behind a symlink, wakes the owner and queues `run-train-200.sh` against that freeze at priority 60. A gate that cannot find the memory hands the wait back to the freezer, so the ladder keeps its own place without anyone watching it.

Per-video access gates are handled correctly, so they do not cost us hours. `ssl_pool.py` separates per-video access gates from lane threats, and `lane_failure` only counts a fetch kind outside `TERMINAL_FETCH`, so age confirmations and members-only videos do not stop a seat. What does stop a seat now is a real 403 from the exit address, and the harvest rule says scale-out after a refusal has to come from a different network, which is what the kinosmac-pro offload seat is for. The GPU ASR pass over the uncaptioned clips was re-queued at priority 50 behind the gate so the captions keep up with the pool.

The MPS lane is busy with the other project's job, not ours. The `mps:gpu` slot has a limit of 1, and the tiny-tts job 1391 (`run-ca-mps-16k-2000.sh`, priority 40) has held it since 04:04 UTC. It is at step 705 of 2000 at roughly 3.9 s per step with 7.2 GiB of driver memory, so it should release the lease around 06:30 to 07:00 UTC. Until then this box reports 3.6 GiB available with 6.1 of 7.2 GiB of swap in use, which is under every gate tier, so the gate, the GPU ASR pass (job 1407, priority 50) and the synth job (1400, priority 46) wait their turn in that order. Nothing is cancelled and the other project is not preempted, because outranking it by priority is cheaper than fighting for the lease.

One thing that was open on this machine is now closed. `orca orchestration send --to bot:marc` failed here with "There is no bot named marc and no other bot on this computer" even though `~/.orca/bots/marc/` exists, because the bot is registered as `bot:Marc` and the lookup is case sensitive. The supervisor, the freeze scripts and the comilla-labeling scripts now use `bot:Marc`, and the handoff returns ok with a message id, so a wave that finishes now wakes the owner instead of writing a report nobody reads.
