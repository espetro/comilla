# VSR dataset scaling evidence and the non-from-scratch training plan

2026-12-24. Desk research plus repo-internal numbers. No new training was run; every WER below is copied from a published paper table or from a harness-recorded run in this repo. Question answered: how much labeled and unlabeled video data does open-vocabulary English lip-reading need, and which training path gets benchmark improvement without training from scratch at our current dataset volume.

Bottom line: supervised-only training needs roughly 400 h of labeled video before WER drops below ~40; every published system that works below that relies on self-supervised or pseudo-label pretraining on hundreds to thousands of unlabeled hours. Our fetch pipeline can plausibly deliver tens of labeled hours in 1-2 weeks, which is inside the published low-resource regime (30 h labeled) only if we also pretrain on unlabeled video or pseudo-label it. The cheapest credible path is a reduced-scale self-supervised pretrain on our own accepted clips followed by fine-tuning, with a research-only reference fine-tune of the published auto_avsr checkpoint as an early calibration experiment. A full USR 2.0 / RAVEn scale pretrain is not affordable on the current Kaggle quota; a 50-100 h unlabeled pilot is.

## 1. Evidence: labeled hours vs unlabeled hours vs WER

All WERs are visual-only (lip-reading) word error rate on the LRS3 test set unless noted. "Unlab" is unlabeled audio-visual video used for self-supervised pretraining or pseudo-label generation; "Lab" is transcribed video used for fine-tuning. LRS3 test is the field's standard open-vocabulary English benchmark; it is research-only for us and is used here only to compare published numbers.

### 1a. Supervised training from scratch (no pretraining)

| Labeled hours | System | V WER (%) | Source |
|---|---|---|---|
| ~0.18 (40 clips x 16 s, ours) | auto_avsr scratch, 60 epochs, MPS | 0.9724 harness WER on 5 held-out clips | this repo, `vsr-youtube-test` suite, `eval/results.jsonl` |
| 23 (LRS3 duration-limited subset) | auto_avsr `vsr_trlrs3_23h_base` | 93.0 | auto_avsr model zoo, github.com/mpc001/auto_avsr README |
| 30 | RAVEn paper "from scratch" Base | 93.4 | RAVEn paper (arXiv 2212.06246), Table 3 |
| 30 | BRAVEn paper "from scratch" regime | ~87-95 across variants | BRAVEn paper (arXiv 2404.02098), Table 4 |
| 223 (LRS2 train) | best supervised VSR | 22.6-30.7 depending on method | RAVEn Table 5, Prajwal et al. VTP 2,676 h -> 22.6 |
| 433-438 (LRS3 trainval) | auto_avsr `vsr_trlrs3_base` | 36.0 (zoo) / 36.3 (paper) | auto_avsr README + paper (arXiv 2303.14307), Table 4 |
| 433, no curriculum | RAVEn "from scratch" Base | 87.3 (39.8 with curriculum) | RAVEn Table 4 |
| 818 (LRW+LRS2+LRS3) | auto_avsr | 33.0 | auto_avsr paper Table 2/4 |
| 1,902 (+VoxCeleb2) | auto_avsr | 23.5 | auto_avsr paper Table 4 |
| 3,448 (+AVSpeech auto-labelled) | auto_avsr | 19.1 | auto_avsr paper Table 4 |
| 90,000 | ViT3D-CM | 17.0 | RAVEn Table 3 |

Reading: below ~100 h labeled, scratch training does not converge to anything usable (WER ~90+, i.e. near chance on open vocabulary). The knee is between 223 h and 438 h; auto_avsr's own 23 h model at 93.0 WER is the same failure mode our 40-clip run showed (train loss fell, val loss rose, memorization). Curriculum and LRW word-level pretraining matter: RAVEn's from-scratch 433 h row is 87.3 without curriculum vs 39.8 with it, so "hours" alone understates what scratch needs.

### 1b. Self-supervised pretraining on unlabeled video, then labeled fine-tuning

This is the only published route to usable WER at tens of labeled hours.

| Unlab hours | Lab hours | Method | V WER (%) | Source |
|---|---|---|---|---|
| 433 | 1 | AV-HuBERT Base, CTC + 4-gram LM | 68.8 (w/o pretrain 98.6) | AV-HuBERT (arXiv 2201.02184), Table C.1 |
| 433 | 10 | AV-HuBERT Base, CTC + 4-gram LM | 57.6 (w/o pretrain 90.8) | same table |
| 433 | 100 | AV-HuBERT Base, CTC + 4-gram LM | 54.2 (w/o pretrain 77.8) | same table |
| 433 | 30 | AV-HuBERT Large | 32.5 | AV-HuBERT Table 1; RAVEn Table 3 |
| 433 | 30 | AV-HuBERT Large + self-training | 28.6 | AV-HuBERT Table C.3 |
| 433 | 30 | BRAVEn Base | 43.4 | BRAVEn (arXiv 2404.02098), Table 3 |
| 403 | 30 | RAVEn Base | 47.0 | RAVEn Table 3 |
| 1,326-1,759 | 30 | AV-HuBERT Large | 32.5 | BRAVEn Table 3 |
| 1,729 | 30 | BRAVEn Base+ / Large | 35.1 / 30.8 | BRAVEn Table 3 |
| 1,729 | 30 | USR Base+ / Large | 28.4 / 26.9 | USR (arXiv 2411.02256), Table 2 |
| 1,729 | 30 | USR 2.0 Base+ / Large | 26.4 / 23.7 | USR 2.0 (arXiv 2602.19316), Table 2 |
| 3,052 | 30 | BRAVEn Large | 24.8; 21.3 w/ self-training; 20.0 +LM | BRAVEn Table 3 |
| 1,326 | 223 (LRS2) | RAVEn Large w/ ST + LM | 17.9 | RAVEn Table 5 |
| 1,759 | 223 (LRS2) | USR | 15.4 | USR Table 4 |
| 2,649 | 223 (LRS2) | USR 2.0 | 12.6 | USR 2.0 Table 3 |
| 1,326 | 433 | USR / USR 2.0 (Base+/Large) | 21.5 / 17.6-21.5 | USR Tables 3-4; USR 2.0 Table 2 |
| 2,649 | 656 (LRS2+LRS3, "Huge") | USR 2.0 | 17.6 | USR 2.0 Table 2 |

Reading: at the published low-resource point (30 h labeled), WER is ~20-35 only with ~1,700-3,000 h of unlabeled pretraining plus self-training and a language model. At 400-500 h unlabeled the same 30 h labeled gives ~43-52. The unlabeled-hours scaling at fixed 30 h labeled (AV-HuBERT, Base, one MFCC-cluster iteration, En-only pretrain): 0 h -> 84.1, 100 h -> 77.8, 400 h -> 68.9, 800 h -> 67.9, 1,759 h -> 59.9 (AV-HuBERT Table 3). Monotonic but with strongly diminishing returns; even 100 h of matched-domain unlabeled video is worth ~6 WER points over none.

### 1c. Pseudo-labelling (the auto_avsr scaling result)

The auto_avsr paper's own scaling experiment is the most relevant precedent for us because it uses exactly our constraint: noisy automatic transcripts of unlabeled video. They transcribed English-filtered VoxCeleb2 (1,307 h) and AVSpeech (1,323 h) with off-the-shelf ASR models and added them to LRS2+LRS3 labeled data (arXiv 2303.14307, Section 4.2, Table 2). VSR WER on LRS3 fell 33.0 -> 19.1 as total training hours went 818 -> 3,448, with most of the gain between 818 h and ~1,900 h. They also found the choice of ASR teacher mattered less than expected: wav2vec 2.0, Whisper and Conformer-Transducer pseudo-labels gave near-identical downstream WER (their Table 1), which means a permissively licensed teacher (Whisper is MIT) is a viable substitute for the research-only ones they used. USR and USR 2.0 are the same idea done semi-supervised: the model labels its own unlabeled data each step; their Tables show self-training worth roughly 4-8 WER points at 30 h labeled (e.g. BRAVEn 30.8 -> 21.3 with ST at 3,052 unlab hours; RAVEn 32.5 -> 24.8 at 1,759 h).

### 1d. What GRID-scale corpora can and cannot show

GRID (CC BY 4.0, ~28 h, 34 speakers, 1,000 fixed sentences, ~51-word grammar) and Lombard GRID are accepted bootstrap data. They can validate the crop pipeline, the ONNX export, decode tiers and relative model comparisons, and `vsr-eval-grid` already does this. They cannot inform open-vocabulary scaling: the grammar is closed, the vocabulary is tiny, and every published result on GRID-style data is a factor of ~10-50 WER better than the same architecture gets on LRS3 open vocabulary. No GRID result should be quoted as evidence about YouTube-style data, and the shipping-permissive suite correctly excludes bootstrap-only sources.

## 2. Recommended training path, ranked

### (a) Self-supervised visual pretraining on unlabeled accepted video, then fine-tune; recommended, with a scaled-down recipe

Evidence: section 1b. This is the only path with published WERs in the usable range at our labeled-data scale. Correction (2026-12-24, `2026-12-24-ssl-pretrain-design.md`): `ahaliassos/usr2` and `ahaliassos/raven` are MIT but ship no pretraining code, so the objective has to be written from the paper. Note also an architecture mismatch: those recipes pretrain a ViT-style AV-HuBERT encoder, while our shipping candidate is the auto_avsr Conformer frontend. Two ways to use the recipe: port the masked-prediction objective onto our own frontend (keeps the auto_avsr architecture and ONNX export path), or adopt the RAVEn/BRAVEn encoder wholesale (larger change, but their fine-tuning numbers are the best published at low resource). The first is less work and keeps M1 parity; the second has the stronger evidence base. This is a real decision point, flagged under Open questions.

Compute estimate (the honest part): AV-HuBERT pretraining used 32-64 V100s for 400K-600K steps per iteration across several clustering iterations (paper Section on training details). RAVEn/BRAVEn pretrain for 150 epochs at ~2,400 frames/step; on 433 h unlabeled that is ~2.4M optimizer steps, on 1,729 h ~9.6M steps. At a plausible 0.5-2 it/s for this model class on one T4, the full recipe is ~300-1,300 T4-hours for the smallest variant and ~4x that for LRS3+Vox2 scale; i.e. 30-130 weeks of the 10 GPU h/week Kaggle cap, or over a year of shared MPS time. Not affordable as published.

What is affordable: a reduced pretrain. The AV-HuBERT Table 3 curve says even 100-400 h of domain-matched unlabeled video helps, and the recipe's epoch count and clustering iterations can be cut (one MFCC-target iteration already gives most of the Base-model gain in their ablations). A pilot of ~50-100 h unlabeled crops, ~30-50 epochs, Base-size model is roughly 50K-200K steps, or ~15-100 T4-hours; one to ten weeks of Kaggle quota, or a bounded MPS block under the `mps:gpu` lease. Expected payoff is modest (single-digit to ~10 WER points at 30 h labeled per the scaling curve) but it is the only lever that addresses the scratch-training wall, and it compounds as the unlabeled pool grows.

### (b) Research-only fine-tune of the published auto_avsr LRS3 checkpoint; recommended as an early calibration experiment, never a shipping path

Fine-tune `vsr_trlrs2lrs3vox2avsp_base` (research-only per the provenance register) on our accepted clips for a few epochs and score through `eval/run.py`. What this tells us: the architecture's ceiling under our data distribution, whether our crop/preprocessing chain loses information versus LRS3-style crops, the realistic WER gap between research-only and what a permissive model might reach, and a strong reference hypothesis for error analysis on `vsr-youtube-test`. What it does not tell us: anything about what scratch or SSL-pretrained permissive weights can achieve (different init, different data mixture, different vocabulary), and its outputs cannot be used as pseudo-labels or distillation targets for shipping weights; the register's distilled-student rule applies, and the checkpoint's own license note covers derivatives. Cost is trivial (fine-tuning only, tens of T4-hours at most). Run it once ~20 h of labeled data exists.

### (c) Augmentation-heavy continued training at small scale; marginal, do the cheap parts only

Assessing the listed techniques against a 250M auto_avsr model at our data scale:

| Technique | Applies? | Note |
|---|---|---|
| Mixed precision | Yes, already partly done | The pilot dtype-selects bf16 on cc>=8 and fp16+GradScaler on T4 (cc 7.5); the 3-epoch MPS run used bf16-mixed at ~0.5 it/s. Keep it; it is a throughput fix, not a quality fix. |
| Structured pruning | No for this goal | Pruning compresses a trained model for deployment; it does not create data efficiency. Our int8 ONNX export already handles size. Revisit only if the shipping model busts the size budget. |
| Activation checkpointing | Marginal | Saves VRAM at ~30% step-time cost. Only relevant if we raise `max-frames` beyond what fits; at 400-1,600 frame batches the 250M model fits in 16 GB T4 / unified MPS memory. Skip until a memory wall is measured. |
| Low-bit optimizers (8-bit Adam etc.) | No | Adam state for 250M params is ~2 GB; the constraint is step throughput and data, not optimizer memory. |
| Sequence packing | Marginal | auto_avsr already batches by frame budget (`max-frames`); clips are <=16 s and CTC alignment is per-clip, so packing buys little and risks label misalignment. Revisit only if dataloader profiling shows step overhead dominates. |

The real "augmentation" that the literature supports is more unlabeled data via pseudo-labels (section 1c), not these engineering knobs.

### (d) What the USR 2.0 paper actually says about dataset curation; correcting the premise

USR 2.0 (arXiv 2602.19316, "Pay Attention to CTC: Fast and Robust Pseudo-Labelling for Unified Speech Recognition", ICLR 2026) is not a dataset-curation paper. It is a pseudo-labelling method paper: it replaces USR's autoregressive teacher pseudo-labels with CTC-driven teacher forcing plus mixed sampling, "halving training time" and improving OOD robustness. There is no unified-corpus curation methodology in it. The curation-relevant facts it does contain: the Huge model trains on "656 labelled hours (LRS2+LRS3) and ~2,500 hours of unlabeled data" (English-filtered VoxCeleb2 + AVSpeech); and its appendix lists the same English-filtering heuristic used since AV-HuBERT; keep VoxCeleb2 utterances only when >60% of decoded words are valid English, yielding 1,326 h from 2,442 h. If the underlying interest is "how did they build the unlabeled pool", the answer is: public corpora plus an ASR-based language filter, which is directly copyable for our YouTube-Commons pool (the corpus already ships language metadata, so the filter is nearly free).

## 3. Milestone proposal

### Fetch-rate math

Observed rate: ~550 clips per 2.5 h wall clock in the first bulk wave (~220 clips/h). Pilot clips run ~12-16 s after cropping (306-367 frames at 25 fps in the MPS validation runs; converter caps at 600 frames / 24 s). That is ~2.0 h of raw footage per 2.5 h wall, i.e. ~0.8 h of media per wall hour before filtering. The README's expected usable yield is ~25% (pilot measured ~25%, hoped to improve with pre-filtering), and `dataset_manifest.py` will reject more for coverage, duplicates and provenance. Central estimate for validated labeled hours: ~0.15-0.25 h per wall hour, or ~4-6 h/day of continuous fetching.

- Week 1 continuous: ~25-40 h validated labeled, ~75-120 h unlabeled-eligible crops.
- Weeks 1-2 continuous: ~50-80 h labeled, ~150-250 h unlabeled-eligible.
- Range honestly wider: rate limits, dedup, speaker/channel concentration and validation failures could halve this; pre-filtering improvements could raise it. Recompute from `dataset-manifest.json` totals after each wave; it already reports clips/hours/splits.

Unlabeled video accrues ~4x faster than labeled because pretraining does not need transcripts or the strict validation bar (it still needs reliable face crops, so the same crop pipeline runs, just with a looser acceptance threshold).

### Experiment sequence as data accumulates

All scores only through `eval/run.py`; the suites are `vsr-youtube-test` (research-reference, informational, the 5 held-out YouTube-Commons clips) and `shipping-permissive-v1` (the only shipping-gate-eligible suite, still `insufficient-data` until 50 clips / 10 speakers). No hand-computed WER anywhere.

- At ~5 h labeled (end of wave 1): negative control already exists (40-clip scratch run, WER 0.97). Train one scratch run at 75 epochs on the ~5 h set to document the wall on the harness suite, and start the unlabeled crop pool for pretraining. Expected: still ~0.9 WER; the point is a clean baseline record, not a quality claim.
- At ~20 h labeled: run the research-only reference fine-tune (path b) on the published auto_avsr checkpoint; cheap, calibrates the domain gap and gives reference hypotheses. In parallel, if the unlabeled pool is >=50 h, run the reduced SSL-pretrain pilot (path a) sized to ~2-4 weeks of Kaggle quota, then fine-tune on the 20 h labeled set. Also worth trying: self-training round; label the unlabeled pool with the best current permissive model (or Whisper on the audio track for clips lacking transcripts) and add high-confidence pseudo-labels to the next supervised run; USR/RAVEn evidence says this is worth several WER points even before SSL pretraining pays off.
- At ~50 h labeled (roughly the published 30-50 h low-resource band): the decision point. If the SSL pilot produced a usable init, fine-tune at this scale and compare against the scratch negative control on `vsr-youtube-test`. If pretraining was skipped or failed, the honest expectation from section 1 is WER still ~60-90 supervised-only; the next lever is then pseudo-label volume (path a variant via Whisper/USR-style self-training on the now ~200 h unlabeled pool) rather than more epochs on 50 h.
- Ongoing: every accepted clip lands in `dataset-manifest.json`; `shipping-permissive-v1` activates automatically at 50 clips / 10 speakers and becomes the only suite whose verdict can gate a shipping artifact.

### Open questions (defaults taken)

1. SSL-pretrain architecture: keep auto_avsr Conformer and port the masked-prediction recipe, vs adopt the RAVEn/BRAVEn ViT encoder. Default: port the recipe onto our frontend first (smaller change, keeps the ONNX export and M1 parity work); revisit if the pilot shows the frontend is the bottleneck.
2. Whisper as pseudo-label teacher for unlabeled clips: Whisper weights are MIT, but running a 1.5B-class model on MPS competes with the `mps:gpu` lease. Default: use `whisper.cpp`/`whisper-small` or the corpus transcripts where present; treat ASR-teacher pseudo-labelling as wave-2 work, not wave-1.
3. Whether the unlabeled pool needs the same face-coverage bar as labeled data. Default: yes for clips entering pretraining (bad crops teach bad features), but the threshold can be looser than the labeled bar since there is no transcript to align.
4. Kaggle quota split between SSL pretrain pilot and supervised fine-tunes. Default: fine-tunes first (they are cheap and produce harness numbers), pretrain pilot gets the remainder once ~50 h unlabeled crops exist.
