# Lip-sync and avatar generator license audit (M3.2a)

Retrieved 2026-12-22. Desk research only: repository LICENSE files, READMEs, Hugging Face cards, papers and published API terms. No generator weights were downloaded, no APIs were called and nothing was signed up for. This is a reading of published terms, not legal advice. Covers the first half of issue #14 (license audit before any pipeline work).

**Superseded in part, 2026-12-31 (owner, `~/rules/licensing.md`, `docs/decisions.md`).** Reading A below (training-set licenses infect MIT/Apache weights) is withdrawn. If the checkpoint files are MIT, Apache-2.0, BSD, or ISC, they may be used for Track B synthetic data. OpenRAIL++, Hunyuan, NC, and commercial-API terms in this audit still block. The findings and Table 1 stay as a license catalog; status for Apache/MIT-tagged weights follows the new rule, not the 2026-12-22 Track B verdicts.

## Findings

I found no pretrained talking-head or lip-sync generator that can be accepted for Track B training-data generation **under the 2026-12-22 conservative reading**. Every strong checkpoint was trained on LRS2, VoxCeleb, HDTF, VFHQ, CelebV-HQ or unnamed internet video, or carries an OpenRAIL / Hunyuan-community / non-commercial grant, or both. Commercial APIs (HeyGen, Hedra, Sync Labs, OmniHuman) are out of scope for a commercial-API-free pipeline and their terms either bar competing products, grant the vendor a training license over inputs and outputs, or both.

Permissive *code* exists and is reusable: MuseTalk (MIT, training scripts released 2025-04-05), LatentSync (Apache-2.0, training scripts included) and IP_LAP (Apache-2.0). Those scripts can be run on video we own. They do not make the published checkpoints acceptable.

The closest Apache-tagged stack is FantasyTalking on Wan2.1-I2V. Both tags are Apache-2.0 and Wan's card says "We claim no rights over the your generate contents". Wan's training data is described only as "a vast amount of image and video data" with no sources or licenses. That is the same posture as Reazon's Japanese AV-HuBERT in the M3.3 audit: `candidate`, do not plan around it.

For M3.2, the Track B synthetic path that survives this audit is: self-owned identities plus CC0 Common Voice or Kokoro-82M driving audio, then either skip a pretrained generator and wait on M3.1/M4 real video, or retrain a MIT/Apache lip-sync architecture on the owned video before using it to multiply audio. Off-the-shelf pretrained generators are blocked.

## Verdict rules used

The statuses are the register's. A permissive license tag does not override the training data: weights trained on research-only data are `research-only`, following the register's existing auto_avsr row and AGENTS.md rule 5. `candidate` means something needed for a decision is still unverified. `rejected` means the artifact is unusable for Track B even as an experiment that might leak into training (proprietary API, explicit bar on using outputs to train other models, or GPL/NC/SA that the policy already excludes).

In Table 1, "Code" is whether the generator's own source may be copied into a Track B tool chain. "Weights" is the published checkpoint. "Out" is whether video produced by those weights may enter a shipping-model training set. "88x88@25" is whether the method, on paper, can emit single-face frames at 25 fps from which an 88x88 mouth crop is in-range; no generator was run, so quality is published resolution/fps only.

## Output-license analysis (does generated video carry obligations?)

Two readings apply. Record both; the register already takes the conservative one.

Reading A, conservative, current policy. Weights trained on research-only data are research-only. Using those weights to synthesise video that then trains a shipping VSR model puts the research-only chain into Track B. Distilled students already inherit non-commercial terms in the register; synthetic crops are the same kind of downstream artifact. This is the reading this audit uses for verdicts.

Reading B, liberal, "output as a new work". Apache-2.0 and MIT grant rights in the software. They do not, by their own text, attach to media the program emits. Several licenses close this gap in writing:

- CreativeML Open RAIL++-M (LatentSync weights point here): "Derivatives of the Model" include "any other model which is created or initialized by transfer of patterns of the weights, parameters, activations or output of the Model ... including ... methods based on the generation of synthetic data by the Model for training the other model." Separately: "Except as set forth herein, Licensor claims no rights in the Output You generate using the Model." Using LatentSync video to train Comilla would make Comilla a Derivative of the Model under the first sentence, even if the video files themselves are not claimed.
- Tencent Hunyuan Community License (HunyuanVideo-Avatar): "You must not use the Tencent Hunyuan Works or any Output or results of the Tencent Hunyuan Works to improve any other AI model (other than Tencent Hunyuan or Model Derivatives thereof)." Also: "For clarity, Outputs by themselves are not deemed Model Derivatives." The bar is on the *use* of the output to train, not on owning the file. Territory excludes the EU, UK and South Korea.
- AV-HuBERT License (already in the M3.3 audit): extends restrictions to "any data produced by the Software".
- HeyGen Terms (effective 2025-03-06, updated 2026-10-16): paid-plan users are assigned rights in User Output, and "does not restrict your ability to use User Output for your own purposes (including for commercial purposes)". The same Terms prohibit using the Services "to build any products or services that are competitive to any portion of the Services". The Help Center restates: "the output may not power a product that competes with HeyGen." Free-plan output is "solely for personal, non-commercial, and internal evaluation purposes."
- Hedra API terms (2024-06-24): access is "for Customer's personal or internal business use only. Customer is not authorized to integrate the Solution or the API into Customer's applications, products or services." Hedra "is entitled to use Customer Content to provide and improve the Solution, including improving and training any algorithmic models".
- MuseTalk README: "The trained model are available for any purpose, even commercially" and "We do not require a MuseTalk credit, watermark, or license notice in the finished videos." The same page says the weights were "trained on the HDTF and private dataset. Please, communicate with the HDTF owner about commercialization issues."

Under reading B, Apache/MIT generators without an output-training clause would leave the video unencumbered *by the model license*. They would still be encumbered by the identity in the frame (whose face) and by the driving audio (whose voice and transcript). Under reading A those generators stay research-only because of their training sets. This audit follows A, and notes B where a license text actually talks about outputs.

## Dataset terms that drive the verdicts

| Data | Published terms | Source |
|---|---|---|
| LRS2 | "non-commercial, academic research. You will need to sign a Data Sharing agreement with BBC Research & Development" | [VGG LRS2](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs2.html) (quoted in the M3.3 audit) |
| VoxCeleb / VoxCeleb2 | Metadata CC BY-SA 4.0; videos are YouTube. SA is excluded by rule 5. Compilers have withdrawn distribution of the videos | [VGG VoxCeleb2](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html) |
| HDTF | Repo LICENSE is GPL-3.0 (the processing code). README: "The HDTF dataset is available to download under a Creative Commons Attribution 4.0 International License." The files are YouTube URLs plus crop/time annotations; copyright in the footage stays with uploaders. MuseTalk's own FAQ tells commercial users to contact the HDTF owner | [MRzzm/HDTF](https://github.com/MRzzm/HDTF) |
| VFHQ | Project page: "The VFHQ dataset is only available to download for non-commercial research purposes. The copyright remains with the original owners of the video." Also: "You agree not to reproduce, duplicate, copy, sell, trade, resell or exploit for any commercial purposes, any portion of the videos and any portion of derived data." `license.txt` on the same site says CC BY 4.0. The agreement page is the stricter grant | [VFHQ](https://liangbinxie.github.io/projects/vfhq/), [license.txt](https://liangbinxie.github.io/projects/vfhq/license.txt) |
| CelebV-HQ | "The CelebV-HQ dataset is available for non-commercial research purposes only." "You agree not to ... exploit for any commercial purposes, any portion of the videos and any portion of derived data." | [CelebV-HQ](https://celebv-hq.github.io/) |
| MEAD | Non-commercial research, approved request (from the M3.3-era talking-head survey; page not re-fetched here, marked unverified if used as a primary) | MEAD project page |
| FFHQ | NVIDIA package: CC BY-NC-SA 4.0. Images: Flickr under mixed BY 2.0 / BY-NC 2.0 / PD / CC0. "All of these licenses allow free use, redistribution, and adaptation for non-commercial purposes." | [NVlabs/ffhq-dataset LICENSE.txt](https://github.com/NVlabs/ffhq-dataset/blob/master/LICENSE.txt) |
| Common Voice (language datasets) | "License: language datasets are CC-0." Domain-specific sets can differ; check the download page | [Mozilla Common Voice docs](https://common-voice.github.io/common-voice-docs/en/datasets/) |
| InsightFace weights | "ALL models are available for non-commercial research purposes only." | [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo) (quoted in the M3.3 audit) |

HDTF's CC BY 4.0 claim covers the annotation dump the authors published. It does not relicense the YouTube videos. MuseTalk's authors treat commercial use of HDTF-trained weights as something the HDTF owner must confirm. This audit treats HDTF-trained weights as `research-only` until that confirmation exists in writing, and even then YouTube provenance plus AGENTS.md rule 5 would need a policy call.

## Table 1: talking-head and lip-sync generators

| Artifact | Code / weights / training data | Verdict | Code | Weights | Out | 88x88@25 |
|---|---|---|---|---|---|---|
| [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) (Rudrabha / Sync Labs) | No LICENSE file (`license: null` on the GitHub API). README: "This repository can only be used for personal/research/non-commercial purposes." Disclaimer: "As the models are trained on the LRS2 dataset, any form of commercial use is strictly prohibited." Author on [issue 104](https://github.com/Rudrabha/Wav2Lip/issues/104): "our model is trained on LRS2 and should not be used for commercial purposes." Commercial path is the Sync.so API | research-only | no | no | no | LRS2 is 25 fps; face ~96x96. Mouth crop is in range. Quality unverified (not run) |
| Wav2Lip reimplementations (`Markfryazino/wav2lip-hq` archived, ONNX ports, `camenduru/Wav2Lip` HF) | Forks of the NC codebase and/or LRS2 checkpoints. An MIT tag on a fork does not relicense LRS2-trained weights | research-only | no | no | no | same as upstream |
| Sync Labs / synclabs.so (Wav2Lip commercial API) | Hosted API. Out of scope (commercial-API-free). No terms fetched beyond the Wav2Lip README pointer | rejected | n/a | n/a | no | n/a |
| [MuseTalk](https://github.com/TMElyralab/MuseTalk) 1.0/1.5 (Tencent Music) | Code MIT, Copyright 2024 Tencent Music Entertainment Group. README: "The code of MuseTalk is released under the MIT License. There is no limitation for both academic and commercial usage." Weights: "The trained model are available for any purpose, even commercially" and "trained on the HDTF and private dataset." NOTICE repeats the HDTF contact requirement. Face region 256x256, "30fps+ on an NVIDIA Tesla V100". Architecture "borrowed from the UNet of the `stable-diffusion-v1-4`". Training scripts released 2025-04-05. Bundles whisper (MIT), sd-vae-ft-mse (NOTICE says MIT), DWPose (Apache-2.0), LatentSync SyncNet (Apache-2.0 code / OpenRAIL++ weights), S3FD | weights research-only; code accepted | yes | no | no (reading A); authors claim yes for inference (reading B), still gated on HDTF | 256x256 face, 25 fps is in range. Quality unverified |
| [LatentSync](https://github.com/bytedance/LatentSync) 1.5/1.6 (ByteDance) | Code Apache-2.0. Weights [ByteDance/LatentSync](https://huggingface.co/ByteDance/LatentSync) tagged `openrail++`; maintainer [confirmed](https://huggingface.co/ByteDance/LatentSync/discussions/3) the text is CreativeML Open RAIL++-M (SDXL LICENSE.md). Paper: trained on "a mixture of VoxCeleb2 and HDTF". [Issue 217](https://github.com/bytedance/LatentSync/issues/217): 1.5 is "VoxCeleb2 train set + HDTF train set + private collected dataset (including chinese data)". Eval converts to 25 fps, 256x256 (1.6 is 512x512). Pipeline uses InsightFace for affine crops. OpenRAIL++ synthetic-data-for-training clause applies | weights research-only; code accepted (InsightFace in the stock pipeline is not) | yes, if InsightFace weights are replaced | no | no (OpenRAIL++ Derivatives include synthetic-data training) | 25 fps, 256 or 512 face. Quality unverified |
| [SadTalker](https://github.com/OpenTalker/SadTalker) | Code Apache-2.0 (README: "The license has been updated to Apache 2.0, and we've removed the non-commercial restriction"). Paper: FaceRender trained on VoxCeleb; PoseVAE/ExpNet on 1890 VoxCeleb clips; HDTF used for test. Bundled extras include GFPGAN, facexlib, and in the old layout Wav2Lip plus dlib 68 | research-only | yes, minus third-party NC extras | no | no | 256/512 render, 25 fps possible. Paper notes teeth artifacts. Quality unverified |
| [VideoReTalking](https://github.com/OpenTalker/video-retalking) | Code Apache-2.0. Paper: D-Net on VoxCeleb (22,496 videos); L-Net and E-Net on LRS2 at 96x96. Disclaimer is Tencent's standard "not an official product" list, not a second license | research-only | yes | no | no | L-Net is 96x96, same scale as auto_avsr crops. Quality unverified |
| [AniPortrait](https://github.com/Zejun-Yang/AniPortrait) | Code Apache-2.0. Paper: Audio2Pose on HDTF; Lmk2Video on VFHQ and CelebV-HQ at 512x512; Audio2Mesh on a one-hour internal speaker. Depends on wav2vec2 and a Stable Diffusion backbone | research-only | yes | no | no | 512x512, fps unverified here. Quality unverified |
| [EchoMimic](https://github.com/antgroup/echomimic) V1 (Ant Group) | Code Apache-2.0. Weights on [BadToBest/EchoMimic](https://huggingface.co/BadToBest/EchoMimic) tagged Apache-2.0. Paper: "We collected approximately 540 hours ... of talking head videos from the internet and supplemented this with the HDTF and CelebV-HQ datasets". 512x512. Disclaimer: "intended for academic research". Depends on sd-vae-ft-mse, sd-image-variations, whisper | research-only | yes | no | no | 512x512. Quality unverified |
| [FantasyTalking](https://github.com/Fantasy-AMAP/fantasy-talking) | Code Apache-2.0. Weights [acvlab/FantasyTalking](https://huggingface.co/acvlab/FantasyTalking). Base [Wan2.1-I2V-14B-720P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) tagged Apache-2.0; card: "We claim no rights over the your generate contents". Wan data: "a vast amount of image and video data", no sources. FantasyTalking's own training set is not stated on the pages read. Audio encoder is facebook/wav2vec2-base-960h | candidate (undocumented data, same class as Japanese AV-HuBERT) | yes | blocked until data is documented | blocked | I2V 720p. Lip-sync quality unverified. Heavy (14B) |
| [LivePortrait](https://github.com/KwaiVGI/LivePortrait) (Kuaishou / KlingTeam) | Code MIT, plus LICENSE addendum: "The models of InsightFace are for non-commercial research purposes only. If you want to use the LivePortrait project for commercial purposes, you should remove and replace InsightFace’s detection models". HF weights tagged MIT. Paper: trained on VoxCeleb, MEAD, RAVDESS, AAHQ, private 4K, 200 h talking-head, LightStage; ~69M frames. Video-driven reenactment, not audio-to-lip. No training scripts | research-only | yes, after replacing InsightFace | no | no | Needs a separate audio-driven driver. Quality unverified |
| [Diff2Lip](https://github.com/soumik-kanad/diff2lip) | README: "licensed under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)". Trained on VoxCeleb2 (first utterance of ~145k videos) | rejected (NC) | no | no | no | n/a |
| [TalkLip](https://github.com/Sxjdwang/TalkLip) | No LICENSE file found. Trained on LRS2. Training depends on AV-HuBERT (research-only, M3.3) | research-only; code not reusable | no | no | no | LRS2 25 fps. Quality unverified |
| [IP_LAP](https://github.com/Weizhi-Zhong/IP_LAP) | Code Apache-2.0. README: "Our models are trained on LRS2" | research-only (code accepted for a retrain) | yes | no | no | LRS2 25 fps. Quality unverified |
| [hallo](https://github.com/fudan-generative-vision/hallo) / [hallo2](https://github.com/fudan-generative-vision/hallo2) | Code MIT. Paper: HDTF plus YouTube and Bilibili, 108.86 h after filtering, 512x512. Bundles InsightFace, Stable Diffusion v1.5, AnimateDiff, wav2vec. hallo2 SR module trains on VFHQ. [hallo3_training_data](https://huggingface.co/datasets/fudan-generative-ai/hallo3_training_data) is CC BY-NC-ND 4.0 | research-only | yes, minus InsightFace and SD-RAIL inits | no | no | 512x512. Quality unverified |
| [HunyuanVideo-Avatar](https://github.com/Tencent-Hunyuan/HunyuanVideo-Avatar) | Tencent Hunyuan Community License, 2025-05-28. Territory excludes EU, UK, South Korea. "You must not use the Tencent Hunyuan Works or any Output or results ... to improve any other AI model". 100M MAU commercial rider | rejected | no | no | no (explicit output-to-train bar) | n/a |
| [SkyReels-A1](https://github.com/SkyworkAI/SkyReels-A1) / V1 / V3 talking-avatar | Skywork Community License ("Other"). V1 NOTICE: portions derived from HunyuanVideo under the Hunyuan community license. Training data not documented on the pages read. SkyReels-V3-A2V-19B is a 19B talking-avatar weight under the same family | rejected for Hunyuan-derived portions; remainder candidate at best | no | no | no | n/a |
| OmniHuman-class (ByteDance OmniHuman-1) | Project page: "Currently, we do not offer services/downloads anywhere". Weights not released. Dreamina API is a commercial service | rejected | n/a | n/a | no | n/a |
| HeyGen API | Terms 2026-10-16. Paid: user is assigned rights in User Output. Free: non-commercial only. Prohibited: "build any products or services that are competitive". Vendor license to train on Your Content, irrevocable. Out of scope (commercial API) | rejected | n/a | n/a | no | n/a |
| Hedra API | API terms 2024-06-24: personal/internal use only, no product integration. Vendor may train on Customer Content. Out of scope | rejected | n/a | n/a | no | n/a |

Single-face: every method above is a single-portrait or single-face-crop generator. Multi-speaker scenes are out of contract for all of them. Comilla's 88x88 mouth crop assumes one face; that matches.

## Table 2: driving-audio TTS (permissive only)

The pipeline is "permissive audio then lip-sync". Common Voice already sits in the register as `candidate` (audio only). TTS is the other way to get transcripts for free.

| Artifact | Terms and data | Verdict | Notes |
|---|---|---|---|
| Mozilla Common Voice, language datasets | CC0. "You agree to not attempt to determine the identity of speakers" | accepted as driving audio (already a register candidate) | Audio only. Needs a face. Validated split is the one to use |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v1.0 | Card `license: apache-2.0`. "trained exclusively on permissive/non-copyrighted audio data": public domain, Apache/MIT, and synthetic audio from closed providers. CC BY remainder: Koniwa tnc <1 h (CC BY 3.0) and SIWIS <11 h (CC BY 4.0). "We welcome the deployment of the model in real use cases" | candidate, likely accepted as the tolerated CC-BY mixed case | Architecture is StyleTTS 2. espeak-ng is a GPL phonemiser fallback; the `misaki` G2P path avoids embedding GPL in a shipped binary. Pin that path. Synthetic-from-closed-TTS training is a policy call, not a license tag |
| [MeloTTS](https://github.com/myshell-ai/MeloTTS) | Code MIT. README: "free for both commercial and non-commercial use." Released voice checkpoints tagged MIT. Training data for those checkpoints is not stated ([issue 177](https://github.com/myshell-ai/MeloTTS/issues/177) unanswered) | candidate (undocumented data); code accepted for a retrain on CC0 | Spanish is listed. Prefer training a voice on Common Voice over shipping the unnamed checkpoint |
| Piper (current `piper-tts` / OHF-Voice) | Engine relicensed GPL-3.0-or-later. Voices are licensed per card, mixed CC BY / CC0 / NC | rejected for the engine (GPL); individual CC0/CC-BY voices are a separate question if driven by non-GPL code | Do not vendor the engine |
| StyleTTS 2 pretrained | Code MIT. Weights have no license file; README requires telling listeners the speech is synthesised | rejected as a shipped driver (no grant) | Kokoro is the Apache-tagged descendant |

## Table 3: whose face (identity sources)

The synthetic video contains a person. That person's likeness is in every training crop. FFHQ is the usual default and is not usable.

| Source | Terms | Verdict | Notes |
|---|---|---|---|
| Self-captured or commissioned talent, written grant covering ML training and redistribution of crops | User-owned | accepted | Matches the M4 flywheel. This is the only identity source that is clean without per-file review |
| Wikimedia Commons talking-head stills or clips, per-file CC0 or CC BY 4.0, no NC/SA | Per file | candidate | M3.3 already flagged the `maxnowack/outloud-lipreading` SOURCES.md list. Each file needs its own row. Likeness/personality rights are not the CC grant |
| FFHQ | NVIDIA compilation CC BY-NC-SA 4.0; images mixed Flickr BY / BY-NC / PD / CC0 | rejected | NC-SA on the package. Flickr ToS also bars scraping and commercial exploitation of Flickr Materials. Do not use as a still identity |
| VoxCeleb, HDTF, VFHQ, CelebV-HQ, MEAD as identity video | research-only or NC as in the dataset table | rejected | These are the faces the blocked generators already memorised |
| Faces generated by Stable Diffusion / OpenRAIL image models | OpenRAIL++ Derivatives include synthetic-data training | rejected as a Track B identity | Also a viseme-quality unknown |
| Pexels / Unsplash portrait stills | Typically photo licenses that allow commercial use of the photo; they do not grant a model-training or likeness right in the person | candidate only after counsel; do not plan around | Not reviewed file-by-file here |

## Recommended stack

There is no accepted pretrained generator. M3.2 cannot be "download MuseTalk, render Common Voice, crop".

Track B synthetic data, if it happens, is this stack:

1. Identity: record or commission talking-head video of people who signed a grant covering training and redistribution of 88x88 crops. Wikimedia Commons CC0/CC-BY stills are a thin extra after per-file review, not a backbone.
2. Audio: Common Voice validated CC0 (preferred, real speech, existing transcripts) and/or Kokoro-82M Apache-2.0 (CC-BY remainder is the tolerated mixed case, with attribution). MeloTTS only after a retrain on CC0, or after its authors document the released-voice data.
3. Lip-sync: do not run any row in Table 1's pretrained weights. Retrain MuseTalk (MIT, scripts exist) or a Wav2Lip-class architecture reimplemented from the paper (do not copy the NC repo) on the owned identity video, then drive those same identities with new CC0/Kokoro audio. LatentSync's Apache-2.0 trainer is the other script, but only with InsightFace weights swapped for MediaPipe (already the M2.3 pick) and without loading the OpenRAIL++ UNet.
4. Crop: existing `crop_mouth.py` / Comilla 88x88@25 fps contract, landmarks from MediaPipe Face Mesh V2 (accepted in M3.3).

If owned identity hours are too few to train a lip-syncer, skip synthetic generation and put the hours into M3.1 real video (GRID CC BY 4.0, per-file Commons, user captures). Auto_avsr's own zoo (23 h to 93 WER vs 438 h to 36 WER) still applies: a generator does not create hours we do not have a legal face for.

1-hour feasibility of an off-the-shelf generator: blocked on license, not on GPU. Feasibility of the retrain path: unmeasured; this audit did not run anything.

## Proposed register rows

| Artifact | Proposed status |
|---|---|
| Wav2Lip official and forks, TalkLip, Diff2Lip | research-only (Diff2Lip: rejected NC) |
| MuseTalk 1.0/1.5 weights, SadTalker weights, VideoReTalking weights, AniPortrait weights, EchoMimic weights, hallo/hallo2 weights, LivePortrait weights, LatentSync 1.5/1.6 weights, IP_LAP weights | research-only |
| MuseTalk code (MIT), LatentSync code (Apache-2.0), IP_LAP code (Apache-2.0), SadTalker/VideoReTalking/AniPortrait/EchoMimic/hallo code minus NC extras | accepted as trainers to run on owned data |
| FantasyTalking + Wan2.1-I2V | candidate (undocumented video data) |
| HunyuanVideo-Avatar, SkyReels Hunyuan-derived portions, OmniHuman, HeyGen, Hedra, Sync Labs | rejected |
| Common Voice language sets as driving audio | accepted |
| Kokoro-82M v1.0 | candidate (CC-BY remainder; closed-TTS synthetic in the mix) |
| MeloTTS released voices | candidate (undocumented data) |
| Piper engine | rejected (GPL) |
| Self-owned / commissioned identities | accepted |
| FFHQ as identity | rejected |
| HDTF / VFHQ / CelebV-HQ / VoxCeleb as identity or training | research-only |

## Not verified

No generator was run, so 88x88 crop quality, viseme accuracy and single-face failure modes are unread empirically. TalkLip's missing LICENSE was checked on the GitHub repo page, not by cloning. MEAD's current terms page was not re-fetched. Hedra's consumer Terms (2026-09-04) and API terms (2024-06-24) may have since diverged; both were read. Wan2.1 and FantasyTalking training sources remain undocumented. Kokoro's closed-provider synthetic audio is described on the card without naming the providers. MuseTalk's `sd-vae-ft-mse` is listed as MIT in NOTICE; Stability's own card for that VAE should be re-read before a retrain lands. InsightFace replacement in LatentSync/LivePortrait/hallo pipelines is a code change, not a license finding. The search covered the named candidates plus the obvious HF/GitHub neighbours and is not exhaustive.
