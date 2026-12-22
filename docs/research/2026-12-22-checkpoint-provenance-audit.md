# Checkpoint and face-model provenance audit (M3.3, M2.3)

Retrieved 2026-12-22. Desk research only: model cards, repository licenses, READMEs and dataset pages. No VSR weights were downloaded and nothing was run or trained. This is a reading of published terms, not legal advice. `docs/provenance-register.md` and `docs/decisions.md` are unchanged; the rows below are input for them. Covers the research part of issue #15 and informs issue #10. `docs/roadmap.md` and `docs/provenance-register.md`, referred to here, are not on `main` yet.

## Findings

I found no VSR-capable checkpoint that can be accepted as a Track B fine-tune init or distillation teacher. Every strong one was trained on LRS2, LRS3, VoxCeleb2 or AVSpeech, or carries an explicit non-commercial license, or both. The one lead with a permissive tag and other data (Reazon's Japanese AV-HuBERT) does not say where its data came from.

For M3.6, plan to train from scratch on accepted data, reusing the Apache-2.0 auto_avsr code. For M2.3, use MediaPipe FaceLandmarker (BlazeFace short range plus Face Mesh V2), converted to ONNX from Google's official files.

## Verdict rules used

The statuses are the register's. A permissive license tag does not override the training data: weights trained on research-only data are `research-only`, following the register's existing auto_avsr row and AGENTS.md rule 5. `candidate` means something needed for a decision is still unverified. In the tables, "Init" is fine-tune init for Track B, "Teacher" is distillation into a shipping model, and "Eval" is use as an isolated research reference that never gates a shipping artifact.

## Dataset terms that drive the verdicts

| Data | Published terms | Source |
|---|---|---|
| LRS2 | "non-commercial, academic research. You will need to sign a Data Sharing agreement with BBC Research & Development" | [VGG LRS2](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs2.html) |
| LRS3 | The dataset page returned 404 on 2026-12-22, so its current text is unverified. The register already treats it as research-only | [VGG LRS3](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs3.html) |
| VoxCeleb2 | "The provided VoxCeleb2 metadata is licensed under a Creative Commons Attribution-ShareAlike 4.0 International License". SA is excluded by rule 5, and the license names the metadata, not the videos | [VGG VoxCeleb2](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html) |
| AVSpeech | "This data is licensed by Google LLC under a Creative Commons Attribution 4.0 International License." The videos themselves are third-party YouTube uploads | [AVSpeech download](https://looking-to-listen.github.io/avspeech/download.html) |
| WIDER FACE | "Creative Common License (cc by-nc-nd)" | [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) |
| 300-W | "The data are provided for research purposes only. Commercial use (i.e., use in training commercial algorithms) is not allowed." | [iBUG 300-W](https://ibug.doc.ic.ac.uk/resources/300-W/) |
| GRID | CC BY 4.0 | [Zenodo 3625687](https://zenodo.org/records/3625687) |

## Table 1: VSR and AVSR weights

| Artifact | Weight terms and training data | Verdict | Init | Teacher | Eval |
|---|---|---|---|---|---|
| [AV-HuBERT, all official variants](https://github.com/facebookresearch/av_hubert) (pretrain, self-training, finetuned VSR/AVSR, noise-robust) | [AV-HuBERT License](https://github.com/facebookresearch/av_hubert/blob/main/LICENSE): "solely for your non-commercial research purposes". Trained on LRS3, VoxCeleb2 | research-only | no | no | restricted, see note 1 |
| Re-hosts of AV-HuBERT: [HereLiesAz/liperty-avhubert-encoder](https://huggingface.co/HereLiesAz/liperty-avhubert-encoder) (`license: other`, AV-HuBERT), [vumichien/AV-HuBERT](https://huggingface.co/vumichien/AV-HuBERT) (tagged Apache-2.0, trained on LRS3 and VoxCeleb2), [nguyenvulebinh/avhubert_encoder_*](https://huggingface.co/nguyenvulebinh/avhubert_encoder_large_noise_pt_noise_ft_433h) (no license) | Upstream Meta terms still apply; an Apache tag on a re-host cannot relicense them | research-only | no | no | prefer upstream |
| [nguyenvulebinh/AV-HuBERT-MuAViC-*](https://huggingface.co/nguyenvulebinh/AV-HuBERT-MuAViC-en) and [facebookresearch/muavic](https://github.com/facebookresearch/muavic) | Card: "CC-BY-NC 4.0". Built on AV-HuBERT | research-only (NC) | no | no | yes |
| [espnet/msk_lrs3_..._avhubert_large](https://huggingface.co/espnet/msk_lrs3_train_avsr_avhubert_large_extracted_en_bpe1000) | Tagged CC-BY-4.0; LRS3 recipe on AV-HuBERT features | research-only | no | no | yes |
| [enactic/japanese-avhubert-*](https://huggingface.co/enactic/japanese-avhubert-large) (Reazon), except `large_noise_pt` | Card tags `license: apache-2.0`, "pretrained on approximately 2,250h of Japanese audio-visual dataset". The cards read name no source or terms for that data. Relationship to Meta's licensed code unverified | candidate | blocked until data is documented | blocked | yes |
| [enactic/japanese-avhubert-large_noise_pt](https://huggingface.co/enactic/japanese-avhubert-large_noise_pt) | `cc-by-nc-4.0` | research-only (NC) | no | no | yes |
| data2vec audio-visual / `data2vec_multimodal` | No released AV checkpoint found. The [fairseq data2vec README](https://github.com/facebookresearch/fairseq/tree/main/examples/data2vec) lists vision, speech and text only (vision is CC-BY-NC). `facebookresearch/data2vec_multimodal` returns 404. Absence is unverified beyond these two places | nothing to register | no | no | no |
| [auto_avsr visual `trlrwlrs2lrs3vox2avsp_base`](https://huggingface.co/nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base) (current English model, rev `de73c3a0`) | Card is an empty template with no license. [auto_avsr](https://github.com/mpc001/auto_avsr#license): "The pre-trained models provided in this repository may have their own licenses or terms and conditions derived from the dataset used for training." LRW, LRS2, LRS3, VoxCeleb2, AVSpeech | research-only (unchanged) | no | no | yes |
| [auto_avsr av](https://huggingface.co/nguyenvulebinh/auto_avsr_av_trlrwlrs2lrs3vox2avsp_base) and [audio](https://huggingface.co/nguyenvulebinh/auto_avsr_audio_trlrwlrs2lrs3vox2avsp_base) siblings | Same empty card, same corpora by name | research-only | no | no | yes |
| [auto_avsr model zoo](https://github.com/mpc001/auto_avsr#model-zoo): `vsr_trlrs3_23h_base`, `vsr_trlrs3_base`, `vsr_trlrs3vox2_base`, `vsr_trlrs2lrs3vox2avsp_base`, `asr_*` | Same dataset-derived note; corpora are in the file names | research-only | no | no | yes |
| [Ma et al. multilingual models](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) (includes the Spanish beta) | [Custom license](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages/blob/master/LICENSE): "individual research and private study"; BBC content "must not be used for training any existing or new technology, algorithms or models that will be sold commercially" | research-only (unchanged) | no | no | yes |
| [eschmechel/auto-avsr-lrs3-vsr-int8-onnx](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) | `license_name: lrs3-research-non-commercial` | research-only (unchanged) | no | no | yes |
| [RecoVox/autoavsr-lrs3-checkpoint](https://huggingface.co/RecoVox/autoavsr-lrs3-checkpoint) | Tagged Apache-2.0 with an otherwise empty card; name says LRS3 | research-only | no | no | no, unknown origin |
| [maxnowack/outloud-lipreading](https://huggingface.co/maxnowack/outloud-lipreading) | "Non-commercial use only." Auto-AVSR encoder; German decoder from Wikimedia Commons clips | research-only | no | no | yes |
| [USR](https://github.com/ahaliassos/usr) code and checkpoints | The repo has no LICENSE file. Checkpoints on LRS3, VoxCeleb2 | research-only; code not reusable | no | no | yes |
| [USR 2.0](https://github.com/ahaliassos/usr2) checkpoints, Base to Huge | Repo LICENSE is MIT; no separate weight license. LRS3, VoxCeleb2, and for Huge also LRS2 and AVSpeech | research-only (code: accepted) | no | no | yes |
| [RAVEn and BRAVEn](https://github.com/ahaliassos/raven) | Repo MIT; checkpoints on LRS3, VoxCeleb2, AVSpeech | research-only (code: accepted) | no | no | yes |
| [DLLM-VSR](https://huggingface.co/jh-y/dllm-vsr) | [Code](https://github.com/JeongHun0716/dllm-vsr) MIT text, weights tagged MIT; "All entries are trained on LRS3". Needs AV-HuBERT or USR 2.0 encoder plus Dream-7B | research-only | no | no | yes |
| [Omni-AVSR](https://github.com/umbertocappellazzo/Omni-AVSR) and [Llama-AVSR](https://github.com/umbertocappellazzo/Llama-AVSR) | No LICENSE found in either repo. LRS2/LRS3 (Llama-AVSR also VoxCeleb2), on AV-HuBERT and Llama. Omni-AVSR's checkpoint links point to a homepage, so weight availability is unverified | research-only | no | no | yes if obtainable |
| [VALLR](https://github.com/MarshallT-99/VALLR) | README: "Creative Commons Attribution-NonCommercial 4.0 International License"; LRS3, LRS2 | research-only (NC) | no | no | yes |
| CIF-Query Bridge ([arXiv 2611.32697](https://arxiv.org/abs/2611.32697)) | No code or weights found. Abstract reports results on CMLR (Mandarin) | nothing to register; release unverified | no | no | no |
| [VSP-LLM](https://github.com/Sally-SH/VSP-LLM) | Repo LICENSE is the AV-HuBERT License; LRS3, also needs LLaMA 2 | research-only | no | no | yes |
| [Zero-AVSR](https://github.com/JeongHun0716/zero-avsr) | CC BY-NC 4.0; needs AV-HuBERT and LLaMA 3.2 | research-only (NC) | no | no | yes |
| [SyncVSR](https://github.com/KAIST-AILab/SyncVSR) | Code MIT; LRW, LRS2, LRS3. Third-party [AI-Hub retrains](https://huggingface.co/jisujang/lipreading_SyncVSR_aihub_0131) are tagged MIT, AI-Hub terms unverified | research-only | no | no | no need |
| Small HF uploads tagged Apache or MIT: `alibabasglab/lip_reading_resnet18`, `ordaktaktak/LipReading`, `ItzAnubis22/lip_reading`, `AnuragShirke/lip-reading-models`, `hbw2355265/LipReading`, `westhnu/articulation-therapy-lipreading` | Cards read do not document data well enough to accept (westhnu says Korean AI-Hub). `hbw2355265` has no weight file. Narrow word or command models by name and size | rejected (undocumented or unfit) | no | no | no |

Note 1: the AV-HuBERT License also bars use "for (i) any commercial or production purposes, ... (iii) purposes of surveillance ... (iv) biometric processing", and extends this to "any data produced by the Software". So its outputs cannot be used as pseudo-labels, and running it on face video for a product team needs a legal reading even as a reference. I would leave it out of the eval set.

## M3.6 recommendation: train from scratch

1. Reuse architecture and training code from auto_avsr (Apache-2.0). RAVEn, BRAVEn and USR 2.0 code is MIT and gives a permissive self-supervised pretraining recipe to run on our own accepted video. That is the practical substitute for a permissive init.
2. No distillation or pseudo-labelling from any checkpoint in Table 1. The register already says distilled students inherit non-commercial terms.
3. Build a new token vocabulary from accepted text. The current `unigram5000` list ships in the auto_avsr repo and was presumably built from the research corpora (unverified).
4. Start small: the M3.6 goal of a smallest viable model fits scratch training. Scratch VSR needs much more data than fine-tuning; auto_avsr's own zoo shows 93.0 WER for the 23 h LRS3 model against 36.0 for the 438 h one (the zoo table lists 438 h on both rows; 23 h comes from the file name). That makes M3.1 and M3.2 the real constraint.
5. Keep one open item: ask Reazon for a written statement of the 2,250 h data sources and terms, and whether Meta's AV-HuBERT License touches their weights. If both are clean, its visual front end could be tried as an init in an ablation. Do not plan around it.

For M3.1: GRID (CC BY 4.0, very small vocabulary) and the Wikimedia Commons clip list in `maxnowack/outloud-lipreading` (`SOURCES.md`, per-video license) are two corpus leads. Neither is reviewed here.

## Table 2: face detection and landmark models

| Model | License and training data | Verdict | Notes |
|---|---|---|---|
| MediaPipe BlazeFace short range | Model card: "Apache License, Version 2.0". "trained and evaluated on consented images of people using a mobile AR application" (Google's own data) | accepted (recommended) | 128x128 input, box plus 6 keypoints |
| MediaPipe Face Mesh V2 (inside FaceLandmarker / Tasks Vision) | Model card: "LICENSED UNDER Apache License, Version 2.0". Smartphone images captured "via an AR (Augmented Reality) application". Cards are bundled in [litert-community/MediaPipe-FaceLandmarker](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) and hosted at `storage.googleapis.com/mediapipe-assets/` | accepted (recommended) | 256x256 face crop with 25% margin, 478 3D points |
| [MediaPipe code](https://github.com/google-ai-edge/mediapipe) and Tasks Vision runtime | Apache-2.0 | accepted | Not needed if we run the converted ONNX in ORT |
| ONNX ports: [t9749/mediapipe-face-landmarker-onnx](https://huggingface.co/t9749/mediapipe-face-landmarker-onnx), `py-feat/mp_facemesh_v2`, `SceneWorks/mp-facemesh-v2` | Tagged Apache-2.0, third-party conversions | candidate | Numerical parity unverified. Convert from the official `.task` ourselves and pin the hash |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | "All files in this directory are licensed under MIT License"; trained on WIDER FACE (NC-ND) | research-only under rule 5 | 5 points, no lip contour. The MIT grant is real, the data is NC; a policy call if wanted |
| RetinaFace, [biubug6](https://github.com/biubug6/Pytorch_Retinaface) | Code MIT; trained on WIDER FACE | research-only under rule 5 | 5 points |
| SCRFD and RetinaFace, [InsightFace](https://github.com/deepinsight/insightface/tree/master/model_zoo) | "ALL models are available for non-commercial research purposes only." | rejected | HF mirrors tagged MIT or Apache do not change this |
| [2D-FAN](https://github.com/1adrianb/face-alignment) | Code BSD-3; trained on 300W-LP family data (from background knowledge; unverified, the README does not say) | research-only | auto_avsr's RetinaFace path uses it |
| [OpenSeeFace](https://github.com/emilianavt/OpenSeeFace) | BSD-2; landmarks trained on LS3D-W and WFLW, detector on WIDER FACE | research-only under rule 5 | 66 points, ships ONNX |
| dlib 68-point predictor | 300-W terms above | research-only | |
| Intel [facial-landmarks-35-adas-0002](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/facial-landmarks-35-adas-0002) | Repo Apache-2.0; validation set is internal, training data not stated | candidate (fallback) | 35 points with 4 outer-lip points and no inner lips. OpenVINO format; ONNX export unverified |
| Intel `landmarks-regression-retail-0009`, `facial-landmarks-98-detection-0001` | Repo Apache-2.0; the cards cite VGGFace2, and WIDER FACE plus VGG2 | rejected | Data chain includes NC sources |

## What Comilla consumes from Apple Vision today

`Sources/Comilla/MouthTracker.swift` runs `VNDetectFaceLandmarksRequest` revision 3 and reads four regions: `leftEye`, `rightEye`, `outerLips`, `innerLips`. It does not use the face contour or nose. The task brief mentions 88 points; the code does not request any 88-point set, and Apple documents 65 and 76 point constellations.

From those regions it derives three anchors (each eye's mean, and the mean of all lip points), fits a similarity transform to fixed mean-face points after a trailing 0.24 s smoothing window, and samples 88x88 grayscale directly (equivalent in size to the reference 96x96 then centre 88x88). `Engine/Model.cpp` applies mean 0.421 and std 0.165. It also computes `openness` (inner lip gap over outer mouth width), which `Recording.swift` uses to gate movement and choose cut points.

MediaPipe Face Mesh is the closest match among the candidates: it has full eye, outer-lip and inner-lip rings, so all three anchors and `openness` can be reproduced. BlazeFace alone gives eyes and a mouth point, which is enough for the crop but not for `openness`. auto_avsr's own [MediaPipe preparation path](https://github.com/mpc001/auto_avsr/tree/main/preparation/detectors/mediapipe) builds its transform from BlazeFace keypoints (right eye, left eye, nose tip, mouth centre) with 96x96 crops and a 12-frame window, which is a useful second reference for parity.

## M2.3 recommendation

1. Use BlazeFace short range plus Face Mesh V2, both converted to ONNX from the official `face_landmarker.task`, run in ORT behind the landmark trait. Skip the blendshape model. Ship the Apache-2.0 license and attribution.
2. Keep Comilla's three-anchor definition first (mean of eye ring, mean of lip rings) and compare crops against the Vision path on recorded fixtures. Pick and verify the mesh indices in the spike.
3. Recalibrate the `openness` thresholds; they were set against Vision's lip points.
4. Test head roll and tracking. The mesh card expects an upright crop (tolerates 8 degrees of roll), so the pipeline has to rotate the face crop from the previous frame's eyes, which MediaPipe's graph normally does for us.

## Proposed register rows

| Artifact | Proposed status |
|---|---|
| AV-HuBERT official weights and re-hosts | research-only |
| MuAViC AV-HuBERT, VALLR, Zero-AVSR, `japanese-avhubert-large_noise_pt` | research-only (NC) |
| USR, USR 2.0, RAVEn, BRAVEn, DLLM-VSR, Omni/Llama-AVSR, VSP-LLM, SyncVSR weights | research-only |
| USR 2.0, RAVEn/BRAVEn code (MIT) | accepted |
| Japanese AV-HuBERT (Apache-tagged variants) | candidate |
| MediaPipe BlazeFace short range and Face Mesh V2 | accepted |
| Third-party MediaPipe ONNX ports; OpenVINO 35-point model | candidate |
| InsightFace SCRFD/RetinaFace weights | rejected |
| YuNet, biubug6 RetinaFace, OpenSeeFace, 2D-FAN, dlib 68 | research-only |

## Not verified

The LRS3 terms page was unreachable. Google Drive and Dropbox checkpoints were not opened, so any license file bundled inside them is unseen. The Japanese AV-HuBERT data sources, the existence of a data2vec AV release elsewhere, CIF-Query Bridge code, ONNX port parity and the OpenVINO 35-point training data are all open. The search covered Hugging Face and GitHub by name and is not exhaustive.
