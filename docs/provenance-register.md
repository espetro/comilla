# Data provenance register

Every corpus, pretrained checkpoint, teacher artifact, synthetic-data generator and evaluation asset that enters training, evaluation gating or shipping is registered here before use. A source without a row does not exist for this project. Status values: `candidate` (unreviewed), `accepted` (license and quality reviewed), `rejected` (with reason), `research-only` (usable in experiments and research-track eval, never in a shipping artifact or its training chain).

Policy (2026-12-23, from tiny-tts and restated in AGENTS.md rule 5): shipped code and weights target Apache-2.0/MIT. CC-BY 4.0 data is the tolerated mixed case — usable with attribution machinery and a why-no-permissive-alternative note; CC0/public-domain/Apache alternatives are preferred wherever volume allows. Whether weights trained on CC-BY data inherit attribution is legally unsettled; the conservative position is to treat them as if they do. GPL/NC/SA never enters a shipping or training chain.

## Checkpoints and model artifacts

| Artifact | License chain | Status | Notes |
|---|---|---|---|
| `nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base` (current English model) | auto_avsr code Apache-2.0; weights trained on LRS3+LRS2+VoxCeleb2+AVSpeech — all research-licensed | **research-only** | ships in the app today as the English model; every derivative (ONNX, int8, fine-tunes, distilled students) inherits non-commercial terms. Label in any distributed artifact |
| Spanish beta checkpoint | same family, explicitly non-commercial per model card | **research-only** | beta channel only |
| `eschmechel/auto-avsr-lrs3-vsr-int8-onnx` (HF) | LRS3 (BBC/TED) terms, research/non-commercial; card states derivatives inherit | **research-only** | reference artifact proving the export recipe; input contract `[1,1,T,88,88]` @25fps, output CTC log-probs (T,5049), 203 MB int8 |
| auto_avsr code (espnet-based training + inference) | Apache-2.0 | accepted | vendored/reference for M1.0 reimplementation and M3.4 training |
| Vendored espnet inside stormhacks2026 | Apache-2.0 (espnet) | accepted | reference only via stormhacks; vendor properly if needed |
| LMSAIH/stormhacks2026 repo | **no LICENSE** | reference-only | ONNX export/quantize/regress pipeline proven there; scripts are reimplemented in `ops/onnx/`, never copied verbatim into shipped code |
| AV-HuBERT / data2vec-AV / other VSR-capable pretrained weights | audit DONE 2026-12-22 (docs/research/2026-12-22-checkpoint-provenance-audit.md) | mostly research-only | **No permissive VSR init or teacher exists.** AV-HuBERT official+rehosts: research-only, and its license bars even eval/pseudo-label use (surveillance/biometric clause). USR/USR2.0/RAVEn/BRAVEn/DLLM-VSR/Omni-AVSR/VALLR/Zero-AVSR/VSP-LLM weights: research-only (code MIT for USR2.0/RAVEn/BRAVEn = accepted, gives permissive self-supervised pretraining recipe). `enactic/japanese-avhubert-*` Apache-tagged variants: **candidate** — 2,250h Japanese AV data undocumented; only open init lead, do not plan around it. data2vec-AV: no release found. auto_avsr model zoo + siblings: research-only (confirmed). RecoVox Apache-tagged LRS3: research-only (data wins over tag). |
| MediaPipe BlazeFace short range + Face Mesh V2 (via `face_landmarker.task` → ONNX) | Apache-2.0 model cards; trained on Google's own consented AR-app images | **accepted (M2.3 pick)** | closest match to Vision landmarks Comilla consumes (eyes, outerLips, innerLips → anchors + openness). Convert from official .task ourselves, pin hash; third-party ONNX ports are candidate-only (parity unverified). Recalibrate `openness` thresholds vs Vision. |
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

## Corpora (audit in progress — M3.1 fills this table)

| Dataset | Lang | License | Hours | Transcript provenance | Status | Notes |
|---|---|---|---|---|---|---|
| LRS3 / LRS2 / VoxCeleb2 / AVSpeech | en | research-only (BBC/TED/YouTube terms) | large | aligned subtitles/manual | research-only | current training chain; never enters Track B |
| CMU-MOSEAS | es/pt/fr (+en?) | verify — likely research | ~hours-scale | manual | candidate | multilingual AV corpus; license text must be quoted before any use |
| GRID | en | CC BY 4.0 | small (1,000 sentences x34 speakers) | manual prompts | candidate | tiny vocabulary — complement, not backbone; flagged by M3.3 audit as a clean lead |
| Wikimedia Commons talking-head clips (maxnowack/outloud-lipreading SOURCES.md list) | per-video licenses | mixed — audit each | small | manual | candidate | per-video license review required; German-focused |
| Common Voice (validated) | multilingual incl. en/es | CC0 | varies | crowd-validated read sentences | candidate | audio only — needs visual pair via M3.2 synthetic pipeline or avatar render |
| How2Sign | en (ASL) | verify | ~80h signing | crowdsourced | candidate | sign language, different articulator — probably rejected for lipreading, confirm |
| TED-LIUM | en | verify (likely research) | ~hundreds h audio | TED subtitles | candidate | audio+subtitles, no video in main release — check AV variants |
| User-captured pairs (B5/M4 flywheel) | user langs | user-owned, consent-first | grows | user-corrected | candidate | opt-in only; the long-term data moat |
| Synthetic lip-sync renders (M3.2) | target langs | depends on generator license — audit FIRST | scalable | TTS/permissive speech + forced alignment | candidate | permissive audio → permissive avatar/lip-sync → crops; generator license is the gate |

## Conventions

- Every row carries the license text source (URL + retrieval date) before status leaves `candidate`.
- `research-only` artifacts may power experiments, reference evals and the Track A app; they never enter a Track B training chain or a shipped permissive artifact.
- Checkpoints and datasets are referenced by hash/revision; binaries never enter git.
