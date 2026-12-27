# Comilla GPUI shell

The cross-platform shell for roadmap M2. On macOS, Windows and Linux a plain launch dictates with the real crates: camera and mouth crops from `crates/capture`, the ONNX model from `crates/decode`, and typing into the focused field from `crates/insert` (Accessibility on macOS, UI Automation on Windows, AT-SPI on Linux). The Swift app in `Sources/` is still what ships. The Windows and Linux paths have not been run on a Windows or Linux desktop.

**Research only.** The English ONNX weights are derivatives of checkpoints trained on LRS2, LRS3, VoxCeleb2 and AVSpeech. Do not ship or redistribute them, and do not read anything here as a recognition quality claim.

```sh
~/.forge/bin/forge build   # plain `cargo build` works where forge is not installed
~/.forge/bin/forge test
./bundle.sh                # target/Comilla GPUI.app, a menu-bar app (LSUIElement)
```

## Building on Linux

There is no Linux package yet. On Debian or Ubuntu these are the libraries the CI job installs before `cargo build`:

```sh
sudo apt-get install clang libclang-dev libc++-dev libc++abi-dev pkg-config libwayland-dev libxkbcommon-dev libxkbcommon-x11-dev libx11-xcb-dev libxcb1-dev libfontconfig-dev libfreetype-dev libv4l-dev
```

ONNX Runtime is linked statically, so there is no `.so` to ship, but the binary needs `libc++1` and `libc++abi1` at run time.

## Release builds

```sh
./bundle.sh --release    # optimized, hardened runtime, zip and sha256 in target/dist
```

`.github/workflows/release-app-rs.yml` builds the macOS archive and a Windows zip from a `release/vX.Y.Z` tag and leaves a draft release. Signing, secrets and what is missing are in [docs/releasing-app-rs.md](../docs/releasing-app-rs.md).

## Model files

Put them in `~/Library/Application Support/Comilla/Models/onnx-en-v1/`, or point `COMILLA_MODEL_DIR` somewhere else. On Windows the folder is under `%APPDATA%` and on Linux under `~/.local/share`. The app only reads that folder. Until the files are there it shows the model setup screen with a "Check again" button.

| File | Needed for | Made by |
| --- | --- | --- |
| `encoder_ctc.int8.onnx` | every mode except hybrid | `ops/onnx/export.py`, then `quantize.py` |
| `tokens.json` | every mode | `ops/onnx/convert.py` |
| `encoder_ctc.int8.with_memory.onnx` | hybrid; used instead of the plain encoder when present | `ops/onnx/expose_memory.py` |
| `decoder_step.onnx` | hybrid | `ops/onnx/export_decoder.py` |

The two MediaPipe models (face detector and landmarks) are built into the binary from `crates/capture/models`. Only English has been exported, so Spanish is unavailable in the real backends.

`COMILLA_DECODE=greedy|beam|hybrid` picks the decoder. Greedy CTC is the default: the CTC-only beam did worse than greedy on the labelled clip, and hybrid takes seconds per utterance (see `docs/decisions.md`, M1.4).

## Camera preview

The camera step of setup, the floating bar and the dashboard show what the model reads: the 88x88 grayscale mouth crop, mirrored, as the Swift app does. It goes away 320 ms after the face is lost, is polled every 40 ms and is held in memory only. Setup turns the camera on only once access is granted, and off when you leave the step or close the window. The stub backends draw a placeholder instead. The face models are loaded at launch, and again for the next session when the camera turns off, so starting the camera does not wait for them unless it is used right after launch.

## Permissions

The app asks for Camera access on the first dictation and needs Accessibility to type. `bundle.sh` signs ad hoc, so macOS may forget both grants after a rebuild. A bare `cargo run` binary has no usage description and cannot ask for the camera; use the bundle.

On Windows there is no TCC equivalent: dictation opens the camera and a failed open is a Problem. Typing uses UI Automation; an elevated window of another integrity level cannot be reached.

On Linux the camera is read through V4L2 and there is no permission prompt either. Typing needs the accessibility bus (AT-SPI), and apps have to expose their fields on it; see `crates/insert/README.md` for what Chromium, Qt and Wayland need. The app asks AT-SPI which field has focus and never types into itself, so it has no app name to show as the destination. Other limits of the Linux path:

- The tray icon is a StatusNotifierItem. GNOME shows it only with the AppIndicator extension.
- Global shortcuts are X11 grabs. Under Wayland they do not fire while a native Wayland window has focus.
- Closing the main window does nothing, as on Windows. Quit from the tray menu or the window's options menu.
- Setup and error text still uses macOS wording, and the buttons that open system settings do nothing.

```sh
open "target/Comilla GPUI.app"
open --env COMILLA_DECODE=hybrid "target/Comilla GPUI.app"
```

## Checking without a camera

```sh
COMILLA_MODEL_DIR=/path/to/onnx target/debug/comilla-app --transcribe clip.mpg
```

This runs the recording through the same capture, segmentation, model and state machine code as a dictation and prints the words. It needs `ffmpeg` on PATH. The camera and the Accessibility write are not part of it.

## What differs from the Swift app

As in the Swift app, words are typed while you mouth them, once two reads agree, into the field that had focus when you started. Typed words are never revised, so the text can differ from what a last read of the whole utterance would give. If a write fails, nothing more is typed and the rest is held for review. Cancelling leaves what was already typed. The lip-movement thresholds that split utterances (START=0.043, SUSTAIN=0.030) were tuned on Apple Vision; on GRID they match MediaPipe's six-frame spread, so they stay.

History is opt-in and off by default, same files as the Swift app (`history.jsonl`, `metrics.json`, `profile.json` under Application Support/Comilla). Learn-from-history builds a permille bonus vector for beam and hybrid decode; greedy CTC (the default) and phrase match ignore it. Held words can be edited before Insert, and a changed text is recorded as a correction. Settings → History → Export dataset… writes a `Comilla Dataset` folder of text pairs inside a folder you pick, in the same format as the Swift app. It is available while Record history is on.

## Flags

`COMILLA_BACKEND=stub` runs the deterministic stubs, with no camera, model or typing, on every OS. `COMILLA_DEMO=recording|review|settings|phrases|model` opens one surface at launch, and any value adds demo states to the options menu and also selects the stubs. `model` opens first-run model setup against an empty temporary folder. `COMILLA_APPEARANCE=light|dark` overrides the system appearance. `COMILLA_STUB_DOWNLOAD=checksum|unavailable|conversion` makes the stub model download fail that way. Preferences live in `~/Library/Application Support/Comilla/gpui-shell-prefs.json`.

On the first launch, when that file does not exist yet, the shell imports the Swift app's settings from `~/Library/Preferences/app.silentprompt.mac.plist`: language, setup state, history toggles, saved phrases, the custom English model and both dictation shortcuts. The import only reads; later changes in either app are not synced.

With the stubs, the shell reads models the Swift app installed under `~/Library/Application Support/Comilla/Models/` and never writes there. The stub download is a stub that writes placeholder files to `~/Library/Application Support/Comilla/gpui-shell-stub-models`.

View tests in `src/views/tests.rs` run on gpui's headless test platform, so they check layout, paint and keyboard handling without opening a window. They do not check how anything looks.

While it runs, the shell holds Control+P and Command+P system-wide. Turn a shortcut off in the window to give the combination back.
