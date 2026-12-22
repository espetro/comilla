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
| AV-HuBERT / data2vec-AV / other VSR-capable pretrained weights | audit pending (M3.3) | candidate | determines scratch-train vs permissive-init fine-tune |
| MediaPipe FaceLandmarker (or chosen face-mesh model) | audit pending (M2.3) | candidate | must be permissive for shipping; model card + training data both checked |

## Corpora (audit in progress — M3.1 fills this table)

| Dataset | Lang | License | Hours | Transcript provenance | Status | Notes |
|---|---|---|---|---|---|---|
| LRS3 / LRS2 / VoxCeleb2 / AVSpeech | en | research-only (BBC/TED/YouTube terms) | large | aligned subtitles/manual | research-only | current training chain; never enters Track B |
| CMU-MOSEAS | es/pt/fr (+en?) | verify — likely research | ~hours-scale | manual | candidate | multilingual AV corpus; license text must be quoted before any use |
| Common Voice (validated) | multilingual incl. en/es | CC0 | varies | crowd-validated read sentences | candidate | audio only — needs visual pair via M3.2 synthetic pipeline or avatar render |
| How2Sign | en (ASL) | verify | ~80h signing | crowdsourced | candidate | sign language, different articulator — probably rejected for lipreading, confirm |
| TED-LIUM | en | verify (likely research) | ~hundreds h audio | TED subtitles | candidate | audio+subtitles, no video in main release — check AV variants |
| User-captured pairs (B5/M4 flywheel) | user langs | user-owned, consent-first | grows | user-corrected | candidate | opt-in only; the long-term data moat |
| Synthetic lip-sync renders (M3.2) | target langs | depends on generator license — audit FIRST | scalable | TTS/permissive speech + forced alignment | candidate | permissive audio → permissive avatar/lip-sync → crops; generator license is the gate |

## Conventions

- Every row carries the license text source (URL + retrieval date) before status leaves `candidate`.
- `research-only` artifacts may power experiments, reference evals and the Track A app; they never enter a Track B training chain or a shipped permissive artifact.
- Checkpoints and datasets are referenced by hash/revision; binaries never enter git.
