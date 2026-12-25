# Contribute to Comilla

Start with the [requirements and model terms](README.md#install). Use the project root for all commands. You can work on Swift code and run local tests without a camera or a model download.

## Local checks

```sh
swift test
clang++ -std=c++20 -IEngine Tests/BeamTests.cpp -o .build/beam-tests
.build/beam-tests
clang++ -std=c++20 -IEngine Tests/ProtocolTests.cpp -o .build/protocol-tests
.build/protocol-tests
uv run --no-project --python 3.12 python -m unittest discover -s Tests -p 'test_*.py'
uv run --no-project --python 3.12 python eval/run.py run --suite fixture-smoke --dry-run
Scripts/typecheck.sh
```

The Swift suite skips clips that are absent and integrations you did not enable. The C++ test exercises the beam decoder. The Python tests use local data to check model reuse, download errors and integrity checks. `Scripts/typecheck.sh` type-checks the training-data and training tools with [Pyrefly](https://pyrefly.org); its scope is set in `pyrefly.toml`.

## Build the app

```sh
Scripts/build.sh
```

This creates `.build/Comilla.app` with English. Use `Scripts/build.sh beta` to include the Spanish beta. A Swift-only build lacks the MLX helper, model files and resources. Use [the source installer](README.md#build-from-source) to test permissions at a stable path.

Run `Scripts/dmg.sh` to make a local English disk image. The packaged app downloads its model on first use. The [release guide](docs/releasing.md) covers verification and distribution.

## Test recognition and typing

Install [FFmpeg](https://ffmpeg.org/download.html) for the video checks. With Homebrew, use `brew install ffmpeg`. Quit other copies of Comilla before shortcut tests.

```sh
Scripts/test.sh
COMILLA_AX_TESTS=1 Scripts/test.sh
```

The script checks file hashes and removes audio from the [public clips](docs/evaluation.md#evaluation-material). It uses frame timestamps and waits for each draft. Each installed language must produce multiple updates before stop. Run `Scripts/build.sh beta` first for the optional Spanish checks.

The second command adds a temporary Mac app with ordinary and secure fields. It needs an unlocked desktop and Accessibility access for the test runner. It checks cursor movement, focus changes, text insertion and password protection. The tests do not activate the camera or change privacy settings.

To exercise the first-run download, build the DMG. Run `COMILLA_DOWNLOAD_TESTS=1 swift test --filter ModelFilesTests`. This opt-in test downloads about 1 GB from the real publishers and checks installation in a temporary directory.

For a visible change, try a clean setup, an upgrade, both appearance modes and Reduce Motion. Check each permission with access on and off. Use a disposable field for direct typing. Confirm the shortcut leaves focus in the target. Check the last few words after stop. Use an empty, isolated prompt for terminal checks.

## How it works

After model setup, the app starts the bundled MLX helper with empty input. This lets macOS check the helper before the first session. The helper exits. The camera stays off.

During dictation, the camera sends video frames to Apple Vision. The app looks for exactly one face. It keeps 88 × 88 grayscale mouth images in memory and samples them at 25 frames per second. It sends these images to the helper through a local pipe. The pipe starts with protocol v2 (`CMLP` plus a version word). stdout is transcript lines only; helper stderr is captured for logs. See [the protocol spec](docs/protocol.md). The helper loads the selected model once per session.

Free dictation starts checking after about 0.8 seconds of movement. It checks again about every 0.4 seconds. The app waits for successive readings to agree before it types. If the model changes a word, the app waits for more context. A pause or stop sends the last words. If the model falls behind, the app skips older drafts and keeps each complete phrase. It splits long stretches of speech near closed lips. Actual delays depend on the Mac and the speaker.

Dictation needs no server, account or network connection. It does not save clips or a transcript history. The last result stays in memory until you clear it, start again or quit. It stores settings and saved phrases in local preferences. With Accessibility enabled, it checks the focused field, selection and resulting text. It skips secure fields and secure keyboard input. Some editors do not support direct insertion.

## Dependencies

[Scripts/requirements.in](Scripts/requirements.in) lists direct build dependencies. The [beta list](Scripts/requirements-beta.in) adds packages for reading Spanish checkpoints. Regenerate the lock files on an Apple silicon Mac after a deliberate update.

```sh
MACOSX_DEPLOYMENT_TARGET=26.2 uv pip compile --python-version 3.12 --only-binary=:all: --generate-hashes Scripts/requirements.in -o Scripts/requirements.txt
MACOSX_DEPLOYMENT_TARGET=26.2 uv pip compile --python-version 3.12 --only-binary=:all: --generate-hashes Scripts/requirements-beta.in -o Scripts/requirements-beta.txt
```

Check the minimum OS of MLX and both model conversions. Verify any changed hashes against the source before you update the script.

## Send a change

Describe the issue, expected outcome and checks you ran. State the macOS and Xcode versions. For recognition changes, distinguish full-face video, mouth crops, muted speech and silent speech. Use synthetic text in examples. Keep personal clips, transcripts, model files, signing credentials and build products out of the repository.

Use [private reporting](SECURITY.md) for security issues.
