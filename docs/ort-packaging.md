# ONNX Runtime dylib packaging

Groundwork for bundling ONNX Runtime next to the future ONNX `lipread` helper. This is not a cutover. The shipping Mac app still links Apple MLX and waits on the M1.4 parity gate (`docs/roadmap.md`).

## How `ort` fetches the runtime

`crates/decode` and `crates/capture` depend on `ort = "=2.0.0-rc.15"`. That crate downloads a prebuilt ONNX Runtime from its maintainer (pyke) at build time and links it. Telemetry is switched off in both crates (`ort::init().with_telemetry(false)`), so nothing about the user's video may leave the device through ORT.

The download is a build-machine artifact, not a git submodule. It lands in the Cargo/forge target directory. On this machine the forge store is `/Volumes/Sandisk/agents/forge-store`; put `CARGO_TARGET_DIR` on that volume when it is mounted (`~/rules/storage.md`).

CPU-only is the intended shipping provider. Do not turn on a CoreML, DirectML or CUDA execution provider in the session until that is an explicit decision.

`ort 2.0.0-rc.15` switched its pyke prebuilts to static linking on every target (`ort` release notes). There is usually no `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` to copy. The helper binary is the runtime.

Measured 2026-12-22, macOS arm64: the release `decode` binary is 26 MB. `otool -L` shows no `libonnxruntime.dylib`. ORT is linked into the helper. The binary also links the system `CoreML.framework` (the pyke prebuilt is built with that EP available). There is nothing extra to copy into `Frameworks` for this build.

## Windows and Linux

`Scripts/bundle-ort.sh` is Darwin-only (`uname` must be Darwin; it uses `otool` and `install_name_tool`). Do not run it on Windows or Linux. The locations below are what a later M2.5 bundle would need.

Default `ort` download (feature `download-binaries`, no `load-dynamic`) puts a static archive in the Cargo target dir, then links it into `decode` / `capture` / `ort-env`:

| Target | pyke archive (CPU-class) | Linked artifact | Extra shared lib to ship |
| --- | --- | --- | --- |
| `aarch64-apple-darwin` | `…+coreml.tar.lzma2` | `libonnxruntime.a` inside the helper | none (`otool -L` has no dylib) |
| `x86_64-pc-windows-msvc` | `…+directml.tar.lzma2` | `onnxruntime.lib` inside the helper | none for CPU EP; DirectML is a Windows component if that EP is turned on |
| `x86_64-unknown-linux-gnu` | `….tar.lzma2` (feature set `none`) | `libonnxruntime.a` inside the helper | none. The prebuilt was compiled with Clang and needs `libc++` at link and run (`libc++1` / `libc++abi1` on Debian) |

The download cache is under the crate's `target` (or `CARGO_TARGET_DIR`): `ort-sys` unpacks into a hashed folder such as `target/<triple>/release/build/ort-sys-*/`. That is a build machine path, not something to vendor.

If a future `ort` build emits a side dylib (`copy-dylibs`, or `load-dynamic` + `ORT_DYLIB_PATH`):

- Windows: `onnxruntime.dll` next to the helper `.exe`. The loader looks in the executable directory, then `PATH`. A zip/msi layout is `Comilla/comilla-decode.exe` + `Comilla/onnxruntime.dll`.
- Linux: `libonnxruntime.so` (sometimes `libonnxruntime.so.1`) next to the helper, with rpath `$ORIGIN` so the helper finds it without `LD_LIBRARY_PATH`. A tarball layout is `bin/comilla-decode` + `lib/libonnxruntime.so*`, or both files in the same directory with `$ORIGIN`.

Find a side library after `cargo build --release` with:

```
# Windows (cmd)
dir /s onnxruntime.dll

# Linux
find "${CARGO_TARGET_DIR:-target}" -name 'libonnxruntime.so*'
```

`ORT_DYLIB_PATH` (runtime, `load-dynamic`) and `ORT_LIB_PATH` (build-time static `.lib`/`.a` directory) override the download. Relative `ORT_DYLIB_PATH` is relative to the running executable, which for `cargo test` is `target/<profile>/deps`.

CI for these crates is `.github/workflows/engine.yml` (`ubuntu-latest` and `windows-latest`). It installs `libc++-dev` on Ubuntu because the static Linux archive still links against libc++.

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
