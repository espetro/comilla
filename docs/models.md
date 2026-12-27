# Language models and terms

[Install](../README.md#install) · [Instalación](../README.es.md#instalación) · [User guide](guide.md)

Comilla’s [MIT License](../LICENSE) covers its original code. The source archive excludes model weights, training data, test clips and compiled libraries. Check each supplier’s terms for your use before you download a model. This project targets research and private study.

| Item | Source and terms |
| --- | --- |
| English | [Auto-AVSR](https://github.com/mpc001/auto_avsr#license), [visual checkpoint](https://huggingface.co/nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base) and [token list](https://github.com/mpc001/auto_avsr/blob/182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000_units.txt). The authors license their code under [Apache 2.0](../Resources/Licenses/AutoAVSR.txt). Their note explains that model terms can depend on the training data. |
| Spanish | [Ma, Petridis and Pantic](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages#model-zoo). The visual model and the Spanish language model come from this project. The [license](../Resources/Licenses/Spanish.txt) sets conditions for research, private study and comparison. It restricts commercial uses of the content. |
| MLX | The local app includes [Apple MLX](https://github.com/ml-explore/mlx) and its [MIT notice](../Resources/Licenses/MLX.txt). |
| Test clips | The optional tests download [public examples](evaluation.md#evaluation-material). They have their own terms. |

Before sharing a built app or using a model commercially, check the rights for the weights, training data and converted files. A license for code alone does not grant those rights.

## Can we include the English model in the DMG?

We have not verified permission to distribute the weights in a public installer. The [exact checkpoint](https://huggingface.co/nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base/blob/de73c3a0b4b275103a27f6a5a6b1d12a2a851867/README.md) lists no license. [Auto-AVSR](https://github.com/mpc001/auto_avsr#license) licenses its code under Apache 2.0 and says the training data can affect model terms. [Hugging Face’s terms](https://huggingface.co/terms-of-service) describe sharing through its service. We found no clear grant for a separate DMG.

Keep both the original and the converted weights out of the public app, installer and source releases. Before bundling either file, obtain written terms from the rights holders that cover the file, the conversion and the planned distribution. A separate download does not establish commercial rights.

## English release

The Mac release recognizes English only. The disk image includes a native MLX helper and [a file list with checksums](../Resources/English.json). The list stamps `runtime: mlx` and `quantization: fp32`; older copies without those keys still decode as mlx/fp32. It contains no weights. On first launch, **Download English · 1 GB** gets the model from Hugging Face and the token table from GitHub. The app checks each SHA-256 digest before conversion. It puts the complete model under `~/Library/Application Support/Comilla/Models/english-v1`. The camera stays off during the download.

If the host is unavailable, you can retry in the app. A failed integrity check discards the download. To download again after a damaged installation, quit Comilla and move the `english-v1` folder to the Trash. Reopen the app.

A source install with `Scripts/install.sh` prepares the same English model at build time. It checks files from the build folder and the installed copy before reuse. [Scripts/models.py](../Scripts/models.py) controls the source installation. [Engine/Pack.cpp](../Engine/Pack.cpp) prepares weights for both installation methods.

## Custom English model

Version 0.4.0 adds a local model choice for people who have compatible weights. Install the standard English model first. Comilla uses its vocabulary and checks the custom model against its network.

1. Stop dictation. Click the smiling quotes. Choose **Settings… → Advanced**.
2. Click **Choose custom model…**. Select one trusted `.safetensors` file. Check its license and source first.
3. Wait for the check to finish. Comilla selects the new file after a successful import. Click **Done**. Try **Preview camera** before you type into another app.
4. To switch back, choose **Default · Auto-AVSR Base**. To import a different file, choose **Replace custom model…**. A failed import keeps your previous selection.

<p align="center"><img src="images/advanced.png" width="300" alt="Settings with Advanced open and the button to choose an English model."></p>

Use the English Auto-AVSR Base visual network and the same 5,049 tokens in the same order. Comilla accepts the original SafeTensors layout or the packed Comilla FP16 layout. The file limit is 1 GiB. The native helper checks tensor names, shapes, types and finite values after conversion. These checks cannot establish the training language, token order, source or accuracy. A generic speech, audio or language model will not work.

Comilla keeps one custom copy in `~/Library/Application Support/Comilla/Models/custom-en-v1`. It leaves the original file alone. Switching to the default keeps the custom copy for later. To remove the copy, select the default, quit Comilla and move only `custom-en-v1` to the Trash. Spanish beta uses its own files.

## Spanish beta

Spanish recognition makes frequent errors. It remains separate from the English release. See [the recognition checks](evaluation.md). Use the beta only for research and private study under the [Spanish model license](../Resources/Licenses/Spanish.txt).

1. Follow the [source build instructions](../README.md#build-from-source). Quit Comilla first.
2. Run `Scripts/install.sh beta` instead of `Scripts/install.sh`. It requires both languages. If a download fails, the installer keeps the previous app.
3. Open `~/Applications/Comilla.app`. Choose **Español · Beta**. Use **Saved phrases** for short prompts.
4. To return to the English release, quit the app and run `Scripts/install.sh`. The replacement includes English only. The backup and build folder can still contain both models.

### If the Spanish host limits downloads

Try the beta install later or use the authors’ alternate links.

1. Open the authors’ [model table](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages#model-zoo). Find **VSR for multiple languages models**.
2. Get the **Spanish** visual model with WER **44.5** (186 MB). Save the original ZIP as `es.zip`. Get the **Spanish** language model (180 MB). Save it as `es-lm.zip`. Use the corresponding link and extraction code in each row. Keep the archives intact.
3. In the source folder, run `mkdir -p .build/downloads`. Put both ZIP files there. In Finder, press **⌘⇧G** to open a hidden folder.
4. Quit Comilla. Run `Scripts/install.sh beta`. Open `~/Applications/Comilla.app` and choose **Español · Beta**.

If you see **Wrong SHA-256**, check the filename and source. Replace only the named file with the exact original. The script checks the bytes before it reads the archive or loads any weights. Leave the checks enabled.
