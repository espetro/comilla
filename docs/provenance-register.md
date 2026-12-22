# Data provenance register

Every corpus, pretrained checkpoint, teacher artifact, synthetic-data generator and evaluation asset that enters training, evaluation gating or shipping is registered here before use. A source without a row does not exist for this project. Status values: `candidate` (unreviewed), `accepted` (license and quality reviewed), `rejected` (with reason), `research-only` (usable in experiments and research-track eval, never in a shipping artifact or its training chain).

Policy (2026-12-23, from tiny-tts and restated in AGENTS.md rule 5): shipped code and weights target Apache-2.0/MIT. CC-BY 4.0 data is the tolerated mixed case — usable with attribution machinery and a why-no-permissive-alternative note; CC0/public-domain/Apache alternatives are preferred wherever volume allows. Whether weights trained on CC-BY data inherit attribution is legally unsettled; the conservative position is to treat them as if they do. GPL/NC/SA never enters a shipping or training chain.

## Checkpoints and model artifacts

| Artifact | License chain | Status | Notes |
|---|---|---|---|
| `nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base` (current English model) | auto_avsr code Apache-2.0; weights trained on LRS3+LRS2+VoxCeleb2+AVSpeech — all research-licensed | **research-only** | ships in the app today as the English model; every derivative (ONNX, int8, fine-tunes, distilled students) inherits non-commercial terms. Label in any distributed artifact |
| Spanish beta checkpoint | same family, explicitly non-commercial per model card | **research-only** | beta channel only |
| `eschmechel/auto-avsr-lrs3-vsr-int8-onnx` (HF) | LRS3 (BBC/TED) terms, research/non-commercial; card states derivatives inherit | **research-only** | reference artifact proving the export recipe; input contract `[1,1,T,88,88]` @25fps, output CTC log-probs (T,5049), 203 MB int8 |
| `ops/onnx/` exported graphs (fp32 747.1 MB / int8 `dyn-pw8-rn16` 203.4 MB, sha256 in `ops/onnx/README.md`) | derivative of the research-only checkpoint above; upstream code Apache-2.0 (`mpc001/auto_avsr` @ `182b6283`) | **research-only** | reproduces bit-identical INT8 vs the spike artifact; gates runtime parity only, never a shipping artifact until Track B produces permissive weights |
| auto_avsr code (espnet-based training + inference) | Apache-2.0 | accepted | vendored/reference for M1.0 reimplementation and M3.4 training |
| ONNX Runtime (via `ort` 2.0.0-rc.15 pyke prebuilts) | MIT (Microsoft ONNX Runtime; pyke redistributes the official builds) | accepted as a runtime library | downloaded at build time, never vendored in git. Telemetry off in `crates/decode` and `crates/capture`. Not shipped in the Mac app until M1.4; bundling path is `docs/ort-packaging.md`. CPU provider only. |
| Vendored espnet inside stormhacks2026 | Apache-2.0 (espnet) | accepted | reference only via stormhacks; vendor properly if needed |
| LMSAIH/stormhacks2026 repo | **no LICENSE** | reference-only | ONNX export/quantize/regress pipeline proven there; scripts are reimplemented in `ops/onnx/`, never copied verbatim into shipped code |
| AV-HuBERT / data2vec-AV / other VSR-capable pretrained weights | audit DONE 2026-12-22 (docs/research/2026-12-22-checkpoint-provenance-audit.md) | mostly research-only | **No permissive VSR init or teacher exists.** AV-HuBERT official+rehosts: research-only, and its license bars even eval/pseudo-label use (surveillance/biometric clause). USR/USR2.0/RAVEn/BRAVEn/DLLM-VSR/Omni-AVSR/VALLR/Zero-AVSR/VSP-LLM weights: research-only (code MIT for USR2.0/RAVEn/BRAVEn = accepted, gives permissive self-supervised pretraining recipe). `enactic/japanese-avhubert-*` Apache-tagged variants: **candidate** — 2,250h Japanese AV data undocumented; only open init lead, do not plan around it. data2vec-AV: no release found. auto_avsr model zoo + siblings: research-only (confirmed). RecoVox Apache-tagged LRS3: research-only (data wins over tag). |
| MediaPipe BlazeFace short range + Face Mesh V2 (via `face_landmarker.task` → ONNX) | Apache-2.0 model cards; trained on Google's own consented AR-app images | **accepted (M2.3 pick)** | closest match to Vision landmarks Comilla consumes (eyes, outerLips, innerLips → anchors + openness). Convert from official .task ourselves, pin hash; third-party ONNX ports are candidate-only (parity unverified). Openness START=0.043 / SUSTAIN=0.030 transfer from Vision (GRID 8-clip six-frame spread, 2026-12-22). `tools/vsr_data` runs the official `float16/1` task file through MediaPipe Tasks, sha256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. |
| Other face models audited | see research doc Table 2 | mostly research-only/rejected | YuNet+biubug6 RetinaFace (WIDER FACE NC-ND), OpenSeeFace, 2D-FAN, dlib68: research-only. InsightFace SCRFD/RetinaFace: rejected (NC weights; HF mirrors don't relicense). Intel 35-point ADAS: candidate fallback (training data unstated). |

## Synthetic-data generators (M3.2a audit DONE 2026-12-22 — docs/research/2026-12-22-lipsync-generator-audit.md)

**No pretrained talking-head/lip-sync generator is accepted for Track B.** All strong checkpoints trained on LRS2/VoxCeleb/HDTF/VFHQ/CelebV-HQ or carry OpenRAIL++/Hunyuan/NC terms; OpenRAIL++-M explicitly counts synthetic-data-for-training as a Derivative; commercial APIs (HeyGen, Hedra, Sync) bar competitive use and/or grant vendors training rights over outputs.

| Artifact | License chain | Status | Notes |
|---|---|---|---|
| MuseTalk code (Tencent Music) | MIT | accepted (retrain only) | training scripts released; weights research-only (HDTF+private data). Reusable if retrained on owned identities |
| LatentSync code (ByteDance) | Apache-2.0 | accepted (retrain only, replace InsightFace) | weights OpenRAIL++ → outputs can't train other models. Stock pipeline's InsightFace weights are NC — must swap |
| IP_LAP code | Apache-2.0 | accepted (retrain only) | LRS2-trained weights research-only |
| FantasyTalking + Wan2.1-I2V | Apache-2.0 tags both; Wan training data undocumented | candidate | same posture as Japanese AV-HuBERT — do not plan around |
| Wav2Lip, SadTalker, VideoReTalking, AniPortrait, EchoMimic, LivePortrait, hallo/hallo2, Diff2Lip, TalkLip, HunyuanVideo-Avatar, SkyReels, OmniHuman | NC/OpenRAIL/Hunyuan/community or undocumented | research-only or rejected | full table in research doc |
| Driving audio: Mozilla Common Voice language sets | CC0 | accepted as driving audio | audio only, needs a face; validated split |
| Kokoro-82M TTS | Apache-2.0 card; trained on permissive+CC-BY remainder | candidate → likely accepted (tolerated CC-BY case) | pin `misaki` G2P path (espeak-ng fallback is GPL); synthetic-from-closed-TTS training is a policy call |
| MeloTTS | code MIT; checkpoint data undocumented | candidate | prefer retraining voice on Common Voice |
| Piper engine | GPL-3.0 | rejected for engine | per-voice CC0/CC-BY may differ if driven by non-GPL code |
| Identity sources: self-captured/commissioned talent | user-owned with written grant | accepted | the only clean source without per-file review; aligns with M4 flywheel |
| Identity sources: Wikimedia Commons per-file CC0/CC-BY | per file | candidate | each file needs its own row; likeness rights ≠ CC grant |

## Corpora (M3.1 audit DONE 2026-12-22 — docs/research/2026-12-22-dataset-license-audit.md)

**Headline: no large permissive open-vocabulary VSR corpus exists for en/es.** Accepted real video is bootstrap-scale only (GRID-family ~32h tiny grammar, AMI ~100h low-res meetings, DeepLips tiny). Track B data = accepted bootstrap corpora + consented user capture (M4 flywheel) + synthetic path (M3.2, reshaped). Attribution + why-no-permissive-alternative notes required on all CC BY rows (short version: no CC0 face video with transcripts exists).

| Dataset | Lang | License | Hours | Transcript provenance | Status | Notes |
|---|---|---|---|---|---|---|
| AMI Meeting Corpus | en | CC BY 4.0 | ~100 meetings (per-face hours lower, faces low-res) | manual orthographic | **accepted** | multi-party closeups; needs frontal/speaking-face filtering; measure effective hours |
| GRID | en | CC BY 4.0 | ~28 (34 speakers x1000 fixed sentences) | fixed prompts + word alignments | **accepted (bootstrap only)** | toy grammar: validates pipeline/crops, cannot teach open-vocab; t21 video missing. Attribution: Cooke, M., Barker, J., Cunningham, S., and Shao, X. (2006). An audio-visual corpus for speech perception and automatic speech recognition. Journal of the Acoustical Society of America, 120(5), 2421-2424. https://doi.org/10.1121/1.2229005 . Source https://spandh.dcs.shef.ac.uk/gridcorpus/ (Zenodo 3625687). Why-no-permissive-alternative: no CC0 English face video with transcripts was found in the M3.1 audit. Eval subset retrieved 2026-12-22. |
| Lombard GRID | en | CC BY 4.0 | ~4-5 (54 speakers) | fixed prompts | **accepted (bootstrap only)** | same limits as GRID |
| DeepLips | pt | CC BY 4.0 | 270 videos, 27 speakers | prompted + manual word alignments | **accepted (tiny)** | 720p30 single-face |
| Pashto AV Speech Corpus | ps | CC0 1.0 | 11.2 video | prompted sentences | candidate | mouth-region 120x120 already cropped; wrong language — pipeline tests + synthetic-transfer checks; confirm MDC download terms |
| TalkingHead-1KH | mixed | CC BY 3.0 per video (uploader-asserted) | ~80k clips >512px | none | candidate | pretraining/self-supervised only; per-video rights + YouTube fetch ToS unresolved |
| HDTF | ? | CC BY 4.0 dataset claim; YouTube-sourced | ? | none | candidate | dataset license can't exceed uploader rights; needs source-rights check |
| YouTube-Commons | en,es,+ | CC BY 4.0 (corpus + per-video `license` field) | 2M video IDs, 22.7M transcript rows | corpus `text` has NO timestamps; YouTube caption track supplies timings | **accepted** | spike DONE 2026-12-22 (docs/research/2026-12-22-youtube-streaming-access.md), pilot fetch DONE same day (tools/vsr_data/youtube_fetch.py): 3 usable clips (306–353 frames, ~100% face coverage) from 12 CC-BY-verified videos via yt-dlp caption json3 + `--download-sections` (360p mp4); 8 skips were non-talking-head videos with no usable face — bulk runs need candidate pre-filtering. Section videos deleted after cropping. Access is unofficial YouTube fetching, user-approved on issue #29; no cookies/auth, public videos only, jittered sleeps. Attribution per clip: channel_id + video_id recorded in clip_id/manifest. Caveat: `original_language` vs `transcription_language` can disagree and there is no explicit translation flag — the fetcher requires both to equal the target language unless `--allow-original-mismatch` |
| YODAS v3 (`espnet/yodas3`, `yodas3.1`) | 102 langs | CC BY 4.0 card (source videos CC BY 3.0) | ~1.1M h audio | timestamped transcripts (segment + word offsets) | candidate (audio only) | WebDataset `.webm` audio + parquet metadata; IDs encrypted, no video, no path back to YouTube IDs — not a VSR source; audio-side use only |
| ID-LR / IDLRW / LRRo | id, ro | CC BY 4.0 record-level | word-level clips | word labels | candidate | source rights per clip need checking; tiny vocab |
| LRS3 / LRS2 / VoxCeleb2 / AVSpeech | en | research-only (BBC/TED/YouTube terms) | large | aligned subtitles | research-only | current training chain; never enters Track B |
| CMU-MOSEAS | es/pt/de/fr | EULA + fair-use sourcing, not retrieved | ~240 total (~60/lang) | manual corrected | **research-only** | most valuable Spanish AV data found; no English; commercial terms would need author outreach (user call) |
| Common Voice (validated) | multilingual | CC0 | varies | crowd-validated | accepted as audio source | audio only — needs visual pair; since Oct 2025 HF-only distribution, confirm download terms |
| LibriSpeech / MLS / MediaSpeech | en + es/fr/de/it/pt/pl/ar/tr/nl | CC BY 4.0 | 1k / ~5k / varies h | read speech | accepted as audio source | audio only — TTS training or driving audio for synthetic path |
| VoxPopuli | 16 langs incl. es | CC0 | ~17k h audio | subtitles | candidate | audio only; read EU Parliament legal notice first |
| People's Speech | en | CC BY / CC BY-SA subsets | large | ? | candidate | use CC BY subsets only |
| Kokoro-82M driving audio (see generator table) | en | Apache-2.0 | synthetic | TTS | candidate→likely accepted | see synthetic-data section |
| How2Sign | en (ASL) | CC BY-NC 4.0 | ~80 | sign translations | **rejected** | NC + wrong articulator |
| TED-LIUM / mTEDx | en, multi | CC BY-NC-ND | hundreds h audio | TED subtitles | **rejected** | NC-ND + no video |
| MuAViC / Seamless Interaction / GLips / CelebV-HQ / VSRo-200 / MDC lip sets / VidTIMIT / RAVDESS / MAVA / LipDigits / Chinese-LiPS / CREMA-D(ODbL) | various | NC/SA/ND variants | small-large | various | **rejected** | share-alike or non-commercial; full notes in research doc |
| User-captured pairs (B5/M4 flywheel + future consented video capture) | user langs | user-owned, consent-first | grows | user-corrected | candidate | opt-in only; THE primary Track B data hope — note: history store holds no video; video capture needs a separate consented feature (gap flagged by tools worker spec) |

## Evaluation assets

Every asset that enters an evaluation suite is registered here. The harness refuses a `shipping-gate` suite whose provenance is not `accepted` (eval manifest loader, `eval/comilla_eval/suites.py`).

| Asset | License chain | Status | Notes |
|---|---|---|---|
| Comilla eval fixtures (`eval/fixtures/`, 3 clips + reference/hypothesis rows) | generated locally from FFmpeg built-in test patterns; transcripts hand-written in this repo | **accepted** | synthetic, no third-party rights, no speech and no lip motion; a passing fixture run proves the harness computes a number, never that recognition works. `app-smoke` suite only, never a quality claim |
| M1.4 ONNX-vs-MLX parity eval set (`eval/datasets/onnx-parity/`) | research-only clips; see rows below | research-only | `.gray` crops are local (gitignored). Gates a runtime switch, never a shipping artifact. First harness row 2026-12-22. Two-clip smoke; the labeled follow-up is `vsr-eval-grid`. |
| M1.4 labeled GRID eval set (`eval/datasets/vsr-eval-grid/`) | GRID CC BY 4.0 (Cooke et al. 2006); Sheffield speaker zips s1/s2/s4/s29, retrieved 2026-12-22 | **accepted** | 40 MouthTracker 88x88 `.gray` crops. Attribution and zip sha256 in `eval/datasets/vsr-eval-grid/subset.json`. Toy grammar; scores a research-only checkpoint, never a shipping gate. `dataset_hash` `a23c6632cdc94cbf80df9f20b44a15b4d019e00826160ff52bdd5d894fcfb6ae` in `eval/results.jsonl` ts 2026-12-22T13:37:59Z. Media gitignored; `references.jsonl` is committed. |
| MultiVSR sample `GBfc471SoSo-00000.mp4` → `english.gray` | LRS3/BBC lineage via [Sindhu-Hegde/multivsr](https://github.com/Sindhu-Hegde/multivsr) sample; GT from that README | **research-only** | 100 frames @25fps after `ops/onnx/fixtures.sh`. Transcript: "So this is part of the Paradise Papers that came out this weekend". Retrieved 2026-12-22. The only labeled clip in the M1.4 suite. |
| TorchAudio AVSR `original.gif` → `face.gray` | torchaudio doc-assets; LRS3-class talking head | **research-only** | 186 frames after `fixtures.sh`. No independent published transcript found in this repo; empty reference so it does not enter corpus WER. Used for argmax and T=151 latency. Retrieved 2026-12-22. |
| M3.5 permissive held-out set (`eval/datasets/shipping-permissive-v1/`) | accepted-provenance data only (M3.1/M3.2 outputs + user-captured pairs) | accepted | generated by `tools/vsr_data/dataset_manifest.py`, empty until enough accepted data lands; a clip gets in only through an accepted Corpora row above. The one suite that may gate a shipping artifact |
| M3 research reference suite (`eval/datasets/research-reference-en/`) | research-only corpora (LRS3/GRID class) | research-only | informational only; isolated from the shipping gate |
| M2.3 offset-study clip (NASA astronaut-candidate interview, `jsc2021m000284`, 12 s cut) | NASA media usage guidelines; not committed to the repo, fetched per `crates/capture/README.md` recipe | accepted (fixture only) | landmark-parity measurement in `tools/offset-study/`; test data only, never training data |
| M2.3 offset-study rerun clips (`nasa2` = same `jsc2021m000284` video, `-ss 280 -t 12`; `grid-s4` = ten concatenated GRID speaker-4 sentences, `s4_*.mpg` re-encoded 25 fps) | NASA media usage guidelines (same video as the row above); GRID CC BY 4.0 Cooke et al. 2006, same accepted source as `vsr-eval-grid` | accepted (fixture only) | landmark-parity rerun in `tools/offset-study/` (issue #10 follow-up, 2026-12-22); measurement inputs only, never training data; media not committed |

## Conventions

- Every row carries the license text source (URL + retrieval date) before status leaves `candidate`.
- `research-only` artifacts may power experiments, reference evals and the Track A app; they never enter a Track B training chain or a shipped permissive artifact.
- Checkpoints and datasets are referenced by hash/revision; binaries never enter git.
