#!/bin/bash
# Locate the ONNX Runtime dylib that `ort` downloaded at build time.
# Copy it into an app bundle's Contents/Frameworks, or print the path.
# See docs/ort-packaging.md. This does not switch the app off MLX.
set -euo pipefail
cd "$(dirname "$0")/.."

usage='Usage: Scripts/bundle-ort.sh [--print] [--prove] [--app PATH] [--crate PATH]'
app=""
crate="crates/decode"
print_only=false
prove=false
while (( $# )); do
    case "$1" in
        --print) print_only=true ;;
        --prove) prove=true ;;
        --app)
            shift
            app=${1:-}
            [[ -n "$app" ]] || { echo "$usage" >&2; exit 2; }
            ;;
        --crate)
            shift
            crate=${1:-}
            [[ -n "$crate" ]] || { echo "$usage" >&2; exit 2; }
            ;;
        -h|--help) echo "$usage"; exit 0 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
    shift
done

if [[ "$(uname -s)" != Darwin ]]; then
    echo "ORT bundling is documented for macOS app layout." >&2
    exit 1
fi

forge=${FORGE:-$HOME/.forge/bin/forge}
if [[ ! -x "$forge" ]]; then
    echo "Install forge first (see docs/decisions.md)." >&2
    exit 1
fi

if [[ -z "${CARGO_TARGET_DIR:-}" && -d /Volumes/Sandisk/agents/cache/cargo ]]; then
    export CARGO_TARGET_DIR=/Volumes/Sandisk/agents/cache/cargo/comilla-decode
fi

echo "Building $crate (ort fetches ONNX Runtime at build time)"
(cd "$crate" && "$forge" build --release --bin decode)

bin=""
for candidate in \
    "${CARGO_TARGET_DIR:-$crate/target}/release/decode" \
    "$crate/target/release/decode"
do
    if [[ -x "$candidate" ]]; then
        bin=$candidate
        break
    fi
done
if [[ -z "$bin" ]]; then
    echo "Could not find the decode binary after the build." >&2
    exit 1
fi
echo "decode binary: $bin"

dylib=""
while IFS= read -r line; do
    case "$line" in
        *onnxruntime*.dylib*)
            path=${line%% (*}
            path=${path##* }
            dylib=$path
            ;;
    esac
done < <(otool -L "$bin")

search_roots=("$crate")
[[ -n "${CARGO_TARGET_DIR:-}" ]] && search_roots+=("$CARGO_TARGET_DIR")
found=$(find "${search_roots[@]}" -name 'libonnxruntime*.dylib' 2>/dev/null | head -n 1 || true)

case "$dylib" in
    ""|@rpath/*|@loader_path/*|@executable_path/*)
        dylib=$found
        ;;
esac
if [[ -z "$dylib" || ! -f "$dylib" ]]; then
    echo "No libonnxruntime dylib. ORT is linked into $bin ($(wc -c < "$bin" | tr -d ' ') bytes)."
    echo "Ship that helper as Contents/MacOS/comilla-decode; Frameworks stays empty of ORT."
    otool -L "$bin"
    if ! "$prove" && ! "$print_only"; then
        echo "No side dylib to copy. Re-run with --print or --prove." >&2
        exit 1
    fi
else
    echo "ORT dylib: $dylib"
    ls -lh "$dylib"
    otool -L "$dylib" | head -n 20
fi

if "$prove"; then
    model=${COMILLA_DECODE_MODEL:-/tmp/avsr-spike/lipread_ctc_comilla.int8.onnx}
    tokens=${COMILLA_DECODE_TOKENS:-/tmp/avsr-spike/tokens.json}
    if [[ ! -f "$model" || ! -f "$tokens" ]]; then
        cache=${COMILLA_ONNX_DIR:-$HOME/.cache/comilla-onnx}
        model=$cache/encoder_ctc.int8.onnx
        tokens=$cache/tokens.json
    fi
    if [[ ! -f "$model" || ! -f "$tokens" ]]; then
        echo "No int8 artifact at $model. Built the CLI; skipped the greedy run." >&2
        echo "Set COMILLA_DECODE_MODEL and COMILLA_DECODE_TOKENS to prove against a real graph." >&2
        exit 0
    fi
    scratch=${TMPDIR:-/tmp}/comilla-ort-prove
    mkdir -p "$scratch"
    python3 -c "import pathlib; pathlib.Path('$scratch/crops.u8').write_bytes(bytes(37 * 88 * 88))"
    echo "Greedy decode of a 37-frame zero crop against $model"
    "$bin" --model "$model" --tokens "$tokens" --input "$scratch/crops.u8" --mode greedy
    echo "ORT session loaded and ran. That is a packaging proof, not a quality score."
fi

if "$print_only"; then
    exit 0
fi
if [[ -z "$app" ]]; then
    if "$prove"; then
        echo "Pass --app PATH if a side dylib appears and should land in Frameworks."
        exit 0
    fi
    echo "$usage" >&2
    exit 2
fi
if [[ -z "$dylib" || ! -f "$dylib" ]]; then
    echo "No dylib to copy into $app." >&2
    exit 1
fi
frameworks="$app/Contents/Frameworks"
mkdir -p "$frameworks"
dest="$frameworks/$(basename "$dylib")"
cp -c "$dylib" "$dest"
install_name_tool -id "@rpath/$(basename "$dest")" "$dest" 2>/dev/null || true
codesign --force --sign - "$dest"
echo "Copied $dest"
otool -L "$dest"
