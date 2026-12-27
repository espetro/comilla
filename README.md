<p align="center">
  <img src="docs/images/comilla.png" width="104" alt="Comilla’s smiling quotation marks">
</p>

<h1 align="center">Comilla</h1>
<p align="center">
  <strong>Type with your lips on a Mac.</strong><br>
  English only · Apple silicon · macOS 26.2+ · <a href="CHANGELOG.md">v0.4.0</a><br>
  <a href="https://comilla.app/#demo">Watch the demo</a> · <a href="README.es.md">Español</a> · <a href="#install">Install</a> · <a href="docs/guide.md">User guide</a> · <a href="docs/evaluation.md">Test results</a> · <a href="CONTRIBUTING.md">Contribute</a>
</p>

Click a text field. Press <kbd>Ctrl</kbd> + <kbd>P</kbd> and mouth an English sentence. Comilla reads your lips with the camera. It types words at your cursor as the model settles on them. Press the same keys to stop. No microphone, clipboard or account required.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/ready-dark.png">
    <img src="docs/images/ready.png" width="364" alt="Comilla with the camera off, English dictation and both shortcuts enabled">
  </picture>
</p>

**Experimental.** Different words can look the same on your lips. Silent speech is especially difficult. Comilla can miss words or get a whole sentence wrong. Start with [saved phrases](docs/guide.md#saved-phrases). Check the text before you send it or run a command. See the [measurements and limitations](docs/evaluation.md).

## Install

Use an Apple silicon Mac with macOS 26.2 or later and a camera. Allow 3 GB of free space. You need internet access once for the 1 GB English model. Read the [model terms](docs/models.md) before installation. This build is for research and private study.

**[Download Comilla 0.4.0 for Mac](https://github.com/IgnacioNavarro/comilla/releases/download/v0.4.0/Comilla-0.4.0.dmg)** · [Verify the download](SECURITY.md#verify-the-download) · [Build from source](#build-from-source)

The disk image and the app have Developer ID signatures and Apple notarization tickets.

1. Save any unsent text. Quit Comilla or Silent Prompt if it is open.
2. Open `Comilla-0.4.0.dmg`. Drag **Comilla** to **Applications**. Eject the disk image.
3. Open **Comilla** from **Applications**. If prompted, click **Download English · 1 GB**. Comilla checks the files and prepares the model on this Mac.

The Mac download recognizes English only. [Spanish is a separate source beta](docs/models.md#spanish-beta). The [Spanish guide](README.es.md) also explains how to dictate in English.

## First use

1. Click **Continue to camera access**. Allow **Camera** when prompted.
2. For direct typing, click **Open Accessibility Settings**. Turn on **Comilla** in **Privacy & Security → Accessibility**. You can also practice inside Comilla with just the camera.
3. Click **Done**. Click a field in another app or an Orca prompt. The first update can replace selected text.
4. Press **Ctrl P** or **⌘P** (or the shortcuts you set in **Settings…**). Wait for the lip preview. Face the camera in good light. Mouth a short sentence such as “See you tomorrow.”
5. Keep the cursor in place. Pause between sentences. Press the shortcut again and wait for the last words. Comilla never presses Return.

**From the menu bar.** Click a text field. Click the smiling quotes and choose **Start dictation**. Use the same menu to stop, edit saved phrases or open **Setup…** again.

To [use a compatible English model](docs/models.md#custom-english-model), open **Settings… → Advanced**. You can switch back to the default there.

| If this happens | Try this |
| --- | --- |
| No words appear in the field | Check Accessibility. If it is on, [reconnect this copy](docs/guide.md#the-switch-is-on-but-typing-is-off). |
| You switched fields | Stop dictation. Click the intended field. Click **Insert** in the floating bar for the remaining words. |
| A shortcut conflicts | Turn it off, pick another combination in **Settings…**, or use **Start dictation**. |
| A sentence comes out wrong | Use **Saved phrases**. Save one short sentence per line. Enable **Match only these phrases**. Pause after each phrase. |

## Privacy

Comilla works offline after model setup. Camera frames and the last result stay in memory on your Mac. The app saves no clips. It keeps no transcript history unless you turn on **Settings… → Record history**, which is off by default. History holds the recognized text, the destination app’s identifier, timing and local counts in `~/Library/Application Support/Comilla`. It never holds video. **Reset…** in the same place deletes it. Comilla stores settings and saved phrases in local preferences. Reset history and clear sensitive phrases before you remove the app.

Accessibility lets Comilla read the active field and its selection. Comilla checks focus before writing. It refuses secure fields and secure keyboard input. Some editors do not support direct typing. The destination app controls what happens to text after insertion.

## Build from source

Use [Xcode](https://developer.apple.com/xcode/) 26.4 or later with Swift 6.3+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open Xcode once to complete setup. Select Xcode in **Settings → Locations → Command Line Tools**. If you have Homebrew, install uv with `brew install uv`.

[Download the source from GitHub](https://github.com/IgnacioNavarro/comilla/archive/refs/heads/main.zip). Unzip it in Downloads. Quit any running copy of Comilla. In Terminal, run the commands below.

```sh
cd ~/Downloads/comilla-main
Scripts/install.sh
open ~/Applications/Comilla.app
```

If you cloned the repository, start in its root and skip the first command. For `Comilla-0.4.0-source.zip`, use `cd ~/Downloads/Comilla-0.4.0` as the first command.

The installer downloads and verifies English at build time. It signs the app locally. It backs up the old copy in your home Applications folder before replacing it. Keep only one active installation. [Update, restore or remove Comilla](docs/guide.md#update-or-remove-comilla).

## Project

The lip-reading models, their training code and data sources live in [comilla-vsr](https://github.com/espetro/comilla-vsr). Read the [contributor guide](CONTRIBUTING.md) to build and test the app. See [how it works](CONTRIBUTING.md#how-it-works), the [release checklist](docs/releasing.md) and [security reporting instructions](SECURITY.md).

Comilla’s original source code is available under the [MIT License](LICENSE). The models, MLX and other third-party material have [separate terms](docs/models.md).
