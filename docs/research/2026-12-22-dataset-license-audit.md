# VSR dataset license audit (M3.1, issue #13)

Retrieval date for every URL below: 2026-12-22. Desk research only: nothing was downloaded beyond web pages, READMEs, record metadata and one paper, no accounts were created, and no video was inspected. Status values follow `docs/provenance-register.md`. The statuses here are recommendations; the register is not edited in this change. This is an engineering read of license text, not legal advice.

## Bottom line

There is no large, permissively licensed, open-vocabulary, continuous VSR corpus in English or Spanish among the sources checked. The usable English real video is GRID and Lombard GRID (clean license, toy grammar) and AMI (clean license, conversational, low resolution). For Spanish I found nothing acceptable beyond 11 samples inside a share-alike set. Track B therefore depends on the M3.2 synthetic pipeline and on consented user capture, with real video mainly for bootstrapping and evaluation.

## Ranked table

Ranked by usefulness to Track B. Hours marked "est." are my arithmetic, not a published figure. "?" means I did not verify it.

| # | Dataset | License | Lang | Hours | Speakers | Transcripts | Face video | Setting | Mouth crops | Recommendation |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | AMI Meeting Corpus | CC BY 4.0 | en | 100 (meetings, not per-face) | ? | manual | yes, per-participant closeups | multi-party | yes, low resolution | accepted |
| 2 | GRID | CC BY 4.0 | en | ~28 est. | 33 with video | fixed prompts, word alignments | yes | single, lab | yes | accepted (bootstrap only) |
| 3 | Lombard GRID | CC BY 4.0 | en | ~4-5 est. | 54 | fixed prompts | yes, front and side | single, lab | yes | accepted (bootstrap only) |
| 4 | Pashto AV Speech Corpus | CC0 1.0 | ps | 11.2 video | 9 | prompted sentences | mouth region only, 120x120 | single | already cropped | candidate (inspect download) |
| 5 | TalkingHead-1KH | CC BY 3.0 per video | mixed, ? | ? (about 80k clips above 512x512) | ? | none | yes | mostly single, ? | yes | candidate (pretraining only) |
| 6 | HDTF | CC BY 4.0 (dataset) | ? | ? | ? | none | yes | single, ? | yes | candidate (rights check) |
| 7 | YouTube-Commons | CC BY 4.0 | en, fr, es, pt, de, ru and more | ? | ? | ASR or captions, ? | no, video IDs only | mixed | only after fetching video | candidate (ToS check) |
| 8 | DeepLips | CC BY 4.0 | pt | ? (270 videos) | 27 | prompted, manual word alignments | yes, 720p | single | yes | accepted (tiny) |
| 9 | ID-LR / IDLRW | CC BY 4.0 (record) | id | ? (105,300 and 48,083 word clips) | ? | word labels | yes | ? | yes | candidate (source rights) |
| 10 | LRRo | CC BY 4.0 (record) | ro | wild >20, lab >5 | wild >35, lab 19 | word labels | yes | ? | yes | candidate (source rights) |
| 11 | Vietnamese VLR (Zenodo) | CC BY 4.0 (record) | vi | ? (~116k pairs) | ? | ASR | yes | ? | ? | rejected (source rights) |
| 12 | CREMA-D | ODbL + DbCL | en | ? | 91 (unverified) | 12 fixed sentences (unverified) | yes | single, acted | yes | rejected (share-alike), coordinator to confirm |
| 13 | CMU-MOSEAS | EULA, not retrieved; fair-use sourcing | es, pt, de, fr | ~240 est. | 1,645 | manual | yes, on request | single, monologue | yes | research-only |
| 14 | LRS2 / LRW | BBC data sharing agreement, non-commercial | en | large, ? | ? | subtitles | yes | ? | yes | research-only |
| 15 | LRS3 | page unreachable | en | large, ? | ? | subtitles | yes | single | yes | research-only (unchanged) |
| 16 | VoxCeleb1/2 | "research purposes", CC BY 4.0, owners keep copyright | multi | ? | 7,000+ | none | YouTube | mostly single | yes | research-only |
| 17 | AVSpeech | CC BY 4.0 annotations only | mixed | ? | ? | none | YouTube IDs | single | only after fetching video | research-only |
| 18 | AVA ActiveSpeaker | CC BY 4.0 labels only | en and others, ? | ? (160 videos) | ? | none | YouTube movies | multi-party | face boxes provided | rejected (no transcripts) |
| 19 | How2Sign | CC BY-NC 4.0, research only | ASL | ~80 | ? | sign translations, ? | yes | single | not useful | rejected |
| 20 | How2 | videos under YouTube License | en, pt | ? | ? | captions, translations | via YouTube | mixed | ? | rejected |
| 21 | TED-LIUM / mTEDx | CC BY-NC-ND (TED) | en, multi | hundreds, ? | ? | TED subtitles | no | single | no | rejected |
| 22 | MuAViC | CC BY-NC 4.0 | multi | ? | ? | ASR and translations, ? | derived from LRS3 and VoxCeleb2, ? | mixed | ? | rejected |
| 23 | GLips | CC BY-NC-ND 4.0 | de | ~80 est. | ? | word labels | yes | parliament | yes | rejected |
| 24 | Seamless Interaction | CC BY-NC 4.0 | ? | ? | ? | ? | yes | dyadic | yes | rejected |
| 25 | CelebV-HQ | non-commercial research | mixed | ? | ? | none | YouTube | single | yes | rejected |
| 26 | VSRo-200 | CC BY-NC 4.0 | ro | 200 | ? | ? | metadata only | podcasts | ? | rejected |
| 27 | MDC Indonesian lip corpora (11) | CC BY-SA 4.0 or CC BY-NC-SA 4.0 | id, jv | ? | 13 across the 11 | prompted | yes | single | yes | rejected |
| 28 | MDC multilingual lip-reading | CC BY-SA 4.0 | ca, en, es, pt, ja, ml, te | 100 samples | 16 | prompted | mouth only | single | already cropped | rejected |
| 29 | VidTIMIT, RAVDESS, MAVA, LipDigits-Children, Chinese-LiPS | NC variants | en and others | small to ? | ? | prompted | yes | single | yes | rejected |

## Accept candidates: per-dataset notes

**AMI Meeting Corpus.** https://groups.inf.ed.ac.uk/ami/corpus/license.shtml : "The AMI corpus and its annotations are released under the Creative Commons Attribution 4.0 license agreement (also called CC BY 4.0)". 100 hours of meetings with manual orthographic transcripts and per-participant closeup cameras (Closeup1-4). Many speakers are non-native English. Captured at 720x576, but the public videos are encoded smaller (350x280), which the signals page (https://groups.inf.ed.ac.uk/ami/corpus/signals.shtml) describes as meant "for research purposes that do not require high resolution video". Effective hours of visible, frontal, speaking face will be well below 100 and need measuring. Older pages and HTML comments mention NC-SA and SA terms; the current license page says CC BY 4.0, and the register row should cite that page.

**GRID.** https://zenodo.org/records/3625687 , license id `cc-by-4.0`. "high-quality audio and video (facial) recordings of 1000 sentences spoken by each of 34 talkers (18 male, 16 female), for a total of 34000 sentences. Sentences are of the form 'put red at G9 now'". Video for talker t21 is missing. The grammar is tiny, so it can validate the training pipeline and crop format but cannot teach open-vocabulary lip reading, and WER on it says nothing about dictation.

**Lombard GRID.** https://zenodo.org/records/3736465 , `cc-by-4.0`. "54 talkers, with 100 utterances per talker (50 Lombard and 50 plain utterances)", front and side video, same grammar and same limits as GRID.

**Pashto Audio-Visual Speech Corpus.** https://datacollective.mozillafoundation.org/datasets/cmuzrhfbd006l07nxoe3inrzq . "License: CC0-1.0" and "released under the CC0 1.0 Universal Public Domain Dedication". 9,421 sentence recordings, 12.67 hours of audio, 11.2 hours of mouth-region VP9 video at 120x120, nine speakers aged 20-35. The card warns that decoding checks do not guarantee transcription accuracy or lip sync. Downloading may require a Mozilla Data Collective account (not verified, none created). Wrong language for the product, but it is the only CC0 mouth video with sentence transcripts found, so it is useful for pipeline tests and for checking synthetic-to-real transfer.

**DeepLips (Portuguese).** https://zenodo.org/records/23145491 , `cc-by-4.0`. 270 videos, 27 speakers, 10 prompted utterances each, 1280x720 at 30 fps, manual word alignments.

**TalkingHead-1KH.** https://raw.githubusercontent.com/tcwang0509/TalkingHead-1KH/master/README.md : "The individual videos were published in YouTube by their respective authors under Creative Commons BY 3.0 license. The metadata file, the download script file ... are made available under MIT license". The README also says "Only videos under permissive licenses are included" and mentions a condition to "distribute any derivative works under the same license", whose scope (metadata and scripts, or videos) should be read in full before acceptance. 500k clips, about 80k above 512x512. No transcripts, so only self-supervised pretraining or ASR pseudo-labels. Fetching from YouTube raises a terms-of-service question, and per-video CC BY claims are uploader assertions.

**HDTF.** https://raw.githubusercontent.com/MRzzm/HDTF/main/README.md : "The HDTF dataset is available to download under a Creative Commons Attribution 4.0 International License". Sourced from YouTube; the dataset license cannot grant more than the uploaders did, and I found no statement that the source videos are CC. No transcripts.

**ID-LR, IDLRW, LRRo.** https://zenodo.org/records/12770253 , https://zenodo.org/records/10432663 , https://zenodo.org/records/3753559 , all `cc-by-4.0` at record level. Word-level, small vocabularies (230, 100 and 21 to 48 words; the LRRo description also mentions "1.1k words", which is inconsistent). ID-LR is described as built from CC BY videos. LRRo wild clips come from the internet, so per-source rights need checking.

**YouTube-Commons and YODAS.** https://huggingface.co/datasets/PleIAs/YouTube-Commons : `cc-by-4.0`, "audio transcripts of 2,063,066 videos shared on YouTube under a CC-By license". https://huggingface.co/datasets/espnet/yodas : `cc-by-4.0`, 369,510 hours, "original content was released under CC BY 3.0". Neither ships video. YouTube-Commons is the most interesting lead for real English and Spanish VSR at scale, because its video IDs point at CC BY uploads that could in principle be face-filtered. Obtaining the video is the problem: I believe YouTube's terms restrict downloading, but I did not retrieve them, so treat that as unverified and as a user decision before anyone fetches anything.

## Research-only and rejected: per-dataset notes

**LRS2 / LRW.** https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs2.html and https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrw1.html : "The package including the videos and the metadata is available for non-commercial, academic research. You will need to sign a Data Sharing agreement with BBC Research & Development". **LRS3**: the VGG page returned 404. A search snippet claimed CC BY-NC-ND 4.0, which I could not verify. Keep research-only.

**VoxCeleb1/2.** https://mm.kaist.ac.kr/datasets/voxceleb/ : "available to download for research purposes under a Creative Commons Attribution 4.0 International License. The copyright remains with the original owners of the video." The CC BY wording does not clear the videos. **AVSpeech.** https://looking-to-listen.github.io/avspeech/download.html : "This data is licensed by Google LLC under a Creative Commons Attribution 4.0 International License", which covers Google's annotations and not the YouTube videos.

**CMU-MOSEAS.** https://aclanthology.org/2020.emnlp-main.141.pdf . Spanish, Portuguese, German and French; no English (the register row should drop "+en?"). 1,000 videos per language; 341, 399, 480 and 425 speakers respectively; average video roughly 209 to 219 s, hence about 58 to 61 hours per language. Transcripts are manual and corrected. The paper sources videos "With licenses allowing for fair usage of their content" and says "a specific EULA (End User License Agreement) is required to download the labels". Raw video is requested by email (about 640 GB for the Europe set, per the SDK readme). The CMU-MultimodalSDK MIT license covers software, not data. I did not retrieve the EULA. This is the most valuable Spanish visual data found, and fair-use sourcing is not a license to train a shipped model, so: research-only. Writing to the authors for commercial terms is possible but is the user's call.

**CREMA-D.** https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/README.md says the dataset "is made available under the Open Database License" and individual contents are "licensed under the Database Contents License". ODbL is share-alike for derivative databases. AGENTS.md names GPL, NC and SA; I read ODbL as falling under SA and recommend rejecting it.

**AVA ActiveSpeaker.** https://research.google.com/ava/download.html : "All datasets listed here are made available by Google Inc. under a Creative Commons Attribution 4.0 International (CC BY 4.0) license". Labels only, movie footage on YouTube, no transcripts. Not usable for VSR.

**How2Sign.** https://how2sign.github.io/ : "published under the Creative Commons Attribution-NonCommercial 4.0 International License" and "publicly available for research purposes only". Also sign language, so wrong articulator. **How2.** https://raw.githubusercontent.com/srvk/how2-dataset/master/README.md : videos carry the "standard YouTube License"; repository contents are offered under "Creative Commons BY-SA 4.0" (data-like content) and/or BSD-2-Clause.

**TED-derived (TED-LIUM, mTEDx).** https://www.ted.com/about/our-organization/our-policies-terms/ted-talks-usage-policy : "CC BY–NC–ND 4.0 International". The LIUM page was not reachable; a third-party mirror (`distil-whisper/tedlium`) is tagged `cc-by-nc-nd-3.0`. OpenSLR 100 (mTEDx) says "CC BY-NC-ND 4.0". All audio and subtitles only; no TED-LIUM audiovisual variant was found.

**MuAViC.** https://raw.githubusercontent.com/facebookresearch/muavic/main/README.md : "CC-BY-NC 4.0". **Seamless Interaction** (https://raw.githubusercontent.com/facebookresearch/seamless_interaction/main/README.md): "licensed under CC-BY-NC 4.0". **CelebV-HQ** (https://raw.githubusercontent.com/CelebV-HQ/CelebV-HQ/main/README.md): "available for non-commercial research purposes only". **GLips**: https://www.inf.uni-hamburg.de/en/inst/ab/wtm/research/corpora.html : "This corpus is distributed under the Creative Commons CC BY-NC-ND 4.0 license ... use the corpus for research purpose only". **VSRo-200**: https://huggingface.co/datasets/vsro200/vsro200 , `cc-by-nc-4.0`.

**Small NC sets.** VidTIMIT (https://zenodo.org/records/158963 , `cc-by-nc-nd-4.0`; the author page has its own research-use terms), RAVDESS (`cc-by-nc-sa-4.0`), LipDigits-Children (`cc-by-nc-4.0`, restricted access), Chinese-LiPS (`cc-by-nc-sa-4.0`). MAVA (https://zenodo.org/records/19326825) is tagged `cc-by-4.0` while its description says "Creative Commons BY-NC-SA licence"; the conflict means reject. One speaker, 205 sentences.

**Mozilla Data Collective lip-reading sets.** Searching the catalogue turned up the CC0 Pashto corpus above, a 100-sample multilingual set under CC-BY-SA-4.0 (which also forbids re-hosting), and a family of Indonesian lip-reading corpora under CC-BY-SA-4.0 or CC-BY-NC-SA-4.0. An audio-only merge of 11 of the Indonesian sets is sold under MDC-DLA-1.0. All rejected.

## Hugging Face hub search

Searches for "lip reading", "visual speech" and "VSR" surfaced nothing that changes the picture. Gated or without a license: `nguyenvulebinh/Audio-Visual-Speech-Recognition-VI`, Thai-Lip-Reading. `alexlicuriceanu/romanian-sentence-lip-reading` is GPL-3.0 and `diddmstjr` confusable-100 is CC BY-NC-SA (both rejected). `MaximilianH/grid-lipread` is a CC BY 4.0 GRID derivative. Several permissive tags cannot be trusted without provenance: `wissemkarous/lipreading` (MIT, apparently GRID-derived, unverified), `Pinch-Research/lipsync-hdtf-training-data` (Apache-2.0 tag on HDTF and teacher-model derivatives), `zhangjinyang/TalkingHead-1KH-audio` (Apache-2.0 tag on a CC BY source), `MartinGuo/TalkingHeadVideo` (MIT, no provenance), `zulense/talking-head-hindi` (Apache-2.0, empty card). A hub license tag alone should never move a row out of `candidate`.

## Not verified

VoxForge (site returned HTTP 522; audio-only and historically GPL as far as I recall, which would reject it), TCD-TIMIT (host did not resolve), OuluVS2 (timed out), MuSE (license not retrieved), MultiVSR (README has no license text), CN-CVS and VoxBlink2 (not checked), CMDP (I could not identify which corpus this refers to). Treat all as not usable until someone retrieves the terms. "Broadcast" corpora beyond LRS2/LRW were not found as a separate permissive source.

## Recommended accepted set for Track B

Accept now: **AMI**, **GRID**, **Lombard GRID**, **DeepLips**. Each needs an attribution entry and the why-no-permissive-alternative note required for CC BY data (short version: no CC0 English face video with transcripts was found).

Accept after inspection: **Pashto AV corpus** (CC0; confirm download terms and spot-check sync).

Hold as candidates pending a source-rights and platform-terms decision: **YouTube-Commons**, **TalkingHead-1KH**, **HDTF**, **ID-LR / IDLRW**, **LRRo**.

None of this is enough to train a competitive open-vocabulary model. GRID-family data is about 32 hours of a tiny grammar, and AMI is meeting footage with small faces. For M3.5, prefer consented user captures for the dictation eval set, with GRID only as a pipeline smoke test.

## Synthetic-data implications (M3.2)

The permissive audio side is in good shape. **Common Voice** is CC0: the Data Collective listings (https://datacollective.mozillafoundation.org/datasets) show "CC0-1.0" per language. Its Hugging Face card says that since October 2025 the datasets are exclusively available there; whether download needs an account was not verified, and neither were the current English and Spanish releases. **LibriSpeech** (https://www.openslr.org/12) is CC BY 4.0, 1,000 hours of English. **MLS** (https://www.openslr.org/94) is CC BY 4.0, covering English, German, Dutch, Spanish, French, Italian, Portuguese and Polish. **VoxPopuli** is tagged CC0 by Meta for the packaged data, 16 languages, but the upstream license line points to the European Parliament legal notice for the raw data. The notice was read on 2026-12-31: treat attribution and URL citation as required, and use the upstream annotation TSVs because the HF parquet rows lack session ids. **People's Speech** has CC BY and CC BY-SA subsets; use only CC BY. **MediaSpeech** (https://www.openslr.org/108) is CC BY 4.0 for French, Arabic, Turkish and Spanish. YODAS is a further CC BY option with the YouTube caveat above. All are audio only, so each needs a rendered face. That leaves two gates that this audit did not clear: the license of the lip-sync generator and its weights and training data (a permissive code license on a generator trained on LRS2 or VoxCeleb does not help), and the source of the identity images or videos being animated, which needs consented, CC0 or generated faces. M3.2 should settle both before rendering anything, then measure transfer on real held-out video, since lip-sync models tend to produce simplified mouth motion and a model can score well on synthetic data while failing on people.

## Suggested register edits (for the coordinator)

Split the combined LRS/VoxCeleb2/AVSpeech row only if useful; all stay research-only. CMU-MOSEAS: research-only, languages es/pt/de/fr, about 240 hours. Common Voice: accepted as audio source once the download terms are confirmed. How2Sign: rejected (NC). TED-LIUM: rejected (NC-ND, no video). Add rows for AMI, GRID, Lombard GRID, DeepLips (accepted) and Pashto AV, YouTube-Commons, TalkingHead-1KH, HDTF (candidate).
