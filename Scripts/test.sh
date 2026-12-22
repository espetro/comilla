#!/bin/bash
# Run after build.sh. The public test clips have no audio track after conversion.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .build/Comilla.app/Contents/MacOS/lipread || ! -x .venv/bin/python ]]; then
    echo "Run Scripts/build.sh before the video tests." >&2
    exit 1
fi
if ! command -v ffmpeg >/dev/null; then
    echo "Install FFmpeg first. See CONTRIBUTING.md." >&2
    exit 1
fi
.venv/bin/python -m unittest discover -s Tests -p 'test_*.py'
mkdir -p .build/fixtures
(
    cd .build/fixtures
    fetch() {
        if [[ ! -f "$1" ]]; then
            curl --retry 3 -fLsS --proto '=https' "$2" -o "$1.part"
            printf '%s  %s\n' "$3" "$1.part" | shasum -a 256 -c -
            mv "$1.part" "$1"
            return
        fi
        printf '%s  %s\n' "$3" "$1" | shasum -a 256 -c -
    }
    fetch face.gif https://download.pytorch.org/torchaudio/doc-assets/avsr/original.gif \
        69731af86cd2d5887d2e031f52887d6458dffd3151684e183830ca662b087034
    fetch english.mp4 https://raw.githubusercontent.com/Sindhu-Hegde/multivsr/af28d8c4b687ee7e41942732eb240e0cdfff3ccd/samples/GBfc471SoSo-00000.mp4 \
        7064ecbd32964576a3169a4e01ee10d170f458217a1a0c47cfc820d57ad96986
    ffmpeg -loglevel error -y -i face.gif -an -pix_fmt yuv420p face.mp4
    ffmpeg -loglevel error -y -i english.mp4 -an -c:v copy en.mp4
    if [[ -s ../Comilla.app/Contents/Resources/Models/es.safetensors ]]; then
        fetch spanish.webm https://upload.wikimedia.org/wikipedia/commons/0/0a/WIKITONGUES-_Azariah_speaking_Spanish.webm \
            09e756e9dca113115f98ba2a431fb1019eeb1c9eb95533b350a0b5e4e7832fe0
        ffmpeg -loglevel error -y -ss 6.689 -i spanish.webm -t 5.08 -an -vf 'fps=25,scale=1280:-2' es.mp4
    fi
)
clang++ -std=c++20 -IEngine Tests/BeamTests.cpp -o .build/beam-tests
.build/beam-tests
clang++ -std=c++20 -IEngine Tests/ProtocolTests.cpp -o .build/protocol-tests
.build/protocol-tests
COMILLA_MODEL_TESTS=1 swift test
