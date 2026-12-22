# Recognition checks

These small tests used earlier local builds. The results describe those runs only. The video replay tests in [the contributor guide](../CONTRIBUTING.md) check both the text and the number of updates.

New quality numbers come from the eval harness instead. The contract is in [the evaluation plan](eval-plan.md); the harness is in [`eval/`](../eval/README.md). The tables below stay as the record of those earlier runs: they carry no model hash and no dataset hash, so they cannot be compared with harness results.

The following checks used one Mac. These small samples do not predict accuracy for a new speaker. A muted video shows someone who spoke aloud. A silent clip shows someone who mouthed the words without sound.

| Real-time replay | First words | Updates before stop | Last words after stop |
| --- | ---: | ---: | ---: |
| English, 4.0 s clip | 1.22 s | 4 | 0.15 s |
| Spanish, 5.0 s clip | 3.81 s | 2 | 0.46 s |

These checks used a muted video in place of the camera. The test sent the shortcut events to the app and used a local Mac text view in place of another app. It started the clip three seconds after launch. Times start at the first frame. The English example matched the reference. The Spanish example missed the opening “Y”.

In an isolated Orca terminal, **Ctrl P** started and stopped a replay of the muted English clip. The prompt received three updates before stop. The last words arrived 0.15 seconds after stop. The text received by the terminal and the line on screen both matched the sentence. A separate check sent six groups of English and Spanish text with accents and punctuation.

Other checks used **⌘P** with focused fields in a native Mac app and a Chromium rich-text editor. WebKit text areas and rich-text editors also accepted successive updates.

| Additional recognition checks | Result |
| --- | --- |
| 20 English LRS3 clips | 40 word edits across 132 reference words with complete clips. A simulation of live updates needed 39. |
| 20 muted Spanish clips | 89 edits across 143 reference words with complete clips. A simulation of live updates needed 87. |
| 63 silently mouthed English clips | 579 edits across 648 reference words with complete clips. A simulation of live updates needed 590. |
| Saved phrases on 68 silent English clips from four speakers | 43 correct matches, 20 rejected and 5 over the length limit. |
| Saved phrases on 20 muted Spanish clips | 17 correct matches and 3 rejected. |

The free dictation checks used prepared mouth crops. The simulation compared predictions every ten frames. It left earlier words in place and skipped previews that would arrive after the clip ended. The results show why free dictation needs review, especially for silent speech.

The saved phrase checks included the answer in each list. The English list had 44 entries. The Spanish list had 20. A separate test with each answer removed produced four false matches in 88 trials. The silent English videos show only the lips. Those checks used rescaled and padded crops directly in the recognizer. The full-face video tests used Vision. Neither test measures the user's live camera.

## Evaluation material

The build contains no test footage. The test script uses a [TorchAudio face clip](https://download.pytorch.org/torchaudio/doc-assets/avsr/original.gif), the [MultiVSR English example](https://github.com/Sindhu-Hegde/multivsr) and [Wikitongues, Azariah speaking Spanish](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Azariah_speaking_Spanish.webm). The Spanish test excerpt runs from 6.689 to 11.769 seconds. The script resizes it and samples it at 25 fps.

Additional checks used [Wikitongues, Regina speaking Spanish](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Regina_speaking_Spanish.webm), [LRS3 test clips](https://huggingface.co/datasets/mattymchen/lrs3-test) and the [TaL corpus](https://ultrasuite.github.io/data/tal_corpus/). Both Wikitongues videos are by Wikitongues via Wikimedia Commons under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The checks used cropped excerpts. See Ribeiro et al. (2021), *TaL: a synchronised multi-speaker corpus of ultrasound tongue imaging, audio, and lip videos*, IEEE SLT.
