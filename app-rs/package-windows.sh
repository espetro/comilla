#!/bin/bash
# Zip the release build into a portable Windows folder. Runs in Git Bash on Windows, after
# `cargo build --release --locked`. It writes target/dist/*.zip and its sha256.
set -euo pipefail
cd "$(dirname "$0")"

version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
target=${CARGO_TARGET_DIR:-target}
name="Comilla-app-rs-$version-windows-x86_64-preview"
dist="$target/dist"
rm -rf "$dist/$name" "$dist/$name.zip"
mkdir -p "$dist/$name/Licenses"

cp "$target/release/comilla-app.exe" "$dist/$name/"
# `ort` links ONNX Runtime statically today. A build that links it dynamically leaves
# onnxruntime.dll beside the exe, and it has to travel with it.
find "$target/release" -maxdepth 1 -iname '*.dll' -exec cp -L {} "$dist/$name/" \;
cp ../LICENSE "$dist/$name/Licenses/Comilla.txt"
cp ../crates/capture/models/LICENSE-APACHE-2.0 "$dist/$name/Licenses/Apache-2.0.txt"
cp THIRD-PARTY.md "$dist/$name/Licenses/"
cat > "$dist/$name/README.txt" <<TEXT
Comilla $version for Windows

A plain launch uses the real camera (Media Foundation), ONNX Runtime decode and UI
Automation typing. COMILLA_BACKEND=stub still selects the stand-ins. This archive has
not been run on Windows hardware, so camera formats, privacy prompts, UIA against
real apps, GPUI windowing and DLL load are unverified.

ort 2.0.0-rc.15 links ONNX Runtime statically; any onnxruntime.dll found beside the
exe is copied in for a later dynamic build.

English ONNX weights are research-only and are not in this zip. Put encoder_ctc.int8.onnx
and tokens.json in %APPDATA%\\Comilla\\Models\\onnx-en-v1, or set COMILLA_MODEL_DIR.

Run comilla-app.exe. If Windows reports a missing VCRUNTIME140.dll, install the Microsoft
Visual C++ Redistributable (x64): https://aka.ms/vs/17/release/vc_redist.x64.exe

The exe is not code signed, so SmartScreen may warn before it runs.
TEXT

(cd "$dist" && 7z a -tzip -bso0 "$name.zip" "$name" && sha256sum "$name.zip" > "$name.zip.sha256")
echo "$dist/$name.zip"
