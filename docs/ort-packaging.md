# ONNX Runtime dylib packaging

Groundwork for bundling ONNX Runtime next to the future ONNX `lipread` helper. This is not a cutover. The shipping Mac app still links Apple MLX and waits on the M1.4 parity gate (`docs/roadmap.md`).

## How `ort` fetches the runtime

`crates/decode` and `crates/capture` depend on `ort = "=2.0.0-rc.15"`. That crate downloads a prebuilt ONNX Runtime from its maintainer (pyke) at build time and links it. Telemetry is switched off in both crates (`ort::init().with_telemetry(false)`), so nothing about the user's video may leave the device through ORT.

The download is a build-machine artifact, not a git submodule. It lands in the Cargo/forge target directory. On this machine the forge store is `/Volumes/Sandisk/agents/forge-store`; put `CARGO_TARGET_DIR` on that volume when it is mounted (`~/rules/storage.md`).

CPU-only is the intended shipping provider. Do not turn on a CoreML or CUDA execution provider in the session until that is an explicit decision.

Measured 2026-12-22, macOS arm64, `ort 2.0.0-rc.15`: the release `decode` binary is 26 MB. `otool -L` shows no `libonnxruntime.dylib`. ORT is linked into the helper. The binary also links the system `CoreML.framework` (the pyke prebuilt is built with that EP available). There is nothing extra to copy into `Frameworks` for this build.

## Where it goes in the app

`Scripts/build.sh` already creates `Contents/Frameworks` for `libmlx.dylib` / `libjaccl.dylib`, with `lipread` linked `@executable_path/../Frameworks`.

```
Comilla.app/Contents/MacOS/lipread          # today's MLX helper
Comilla.app/Contents/MacOS/comilla-decode   # future ONNX helper: the 26 MB binary
Comilla.app/Contents/Frameworks/            # libonnxruntime.dylib only if otool reports one
```

`Scripts/bundle-ort.sh` builds `crates/decode`, prints how it is linked, and copies a side dylib into Frameworks when one exists. It does not change which helper the app launches.

## Signing and notarization

The ONNX helper is signed like today's `lipread`:

```
codesign --force --timestamp --options runtime --identifier "$bundle.lipread" \
    --sign "$COMILLA_SIGNING_IDENTITY" Contents/MacOS/comilla-decode
```

`Scripts/dmg.sh --notarize` already walks `Contents/Frameworks/*.dylib` with the same flags. If a later `ort` emits `libonnxruntime.dylib`, drop it in Frameworks and that loop signs it.

CPU ORT does not need `allow-jit`. Linking the system CoreML.framework does not add an entitlement by itself. Do not add `com.apple.security.cs.allow-jit` until an execution provider actually needs it.

Ad-hoc local builds (`codesign --force --sign -`) match `Scripts/build.sh`. Notarization is user-gated (`docs/autonomy-policy.md`).

## Local proof

`Scripts/bundle-ort.sh --prove` builds `crates/decode`'s `decode` CLI with forge, runs greedy CTC on a synthetic 37-frame crop against the int8 artifact (`/tmp/avsr-spike/lipread_ctc_comilla.int8.onnx` or `COMILLA_ONNX_DIR`), and reports where the dylib would land. The transcript of a zero crop is not a quality claim.

```
Scripts/bundle-ort.sh --prove
Scripts/bundle-ort.sh --print
Scripts/bundle-ort.sh --app .build/Comilla.app
```

## What this does not do

- It does not replace `MacOS/lipread` or change `Recognizer.Session`.
- It does not vendor ORT into git.
- It does not notarize. That stays on `Scripts/dmg.sh --notarize` when a human ships.
