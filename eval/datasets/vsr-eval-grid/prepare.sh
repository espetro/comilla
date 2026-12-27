#!/bin/bash
# Download the frozen 40-clip GRID subset, crop with MouthTracker, symlink the
# M1.4 checkpoints. Does not write score records.
#
#     eval/datasets/vsr-eval-grid/prepare.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
mkdir -p "$here/clips" "$here/models"

if [[ -d /Volumes/Sandisk/agents/tmp && -w /Volumes/Sandisk/agents/tmp ]]; then
    default_grid=/Volumes/Sandisk/agents/tmp/comilla-grid
else
    default_grid=${HOME}/.cache/comilla-grid
fi
grid_dir=${COMILLA_GRID_DIR:-$default_grid}
mkdir -p "$grid_dir/source" "$grid_dir/mpg" "$grid_dir/align"

onnx_dir=${COMILLA_ONNX_DIR:-/Volumes/Sandisk/agents/tmp/comilla-onnx}
if [[ ! -d $onnx_dir/fixtures ]]; then
    onnx_dir=${HOME}/.cache/comilla-onnx
fi

crop_bin=${COMILLA_CROP:-$onnx_dir/fixtures/crop}
if [[ ! -x $crop_bin ]]; then
    mkdir -p "$grid_dir"
    swiftc -O -parse-as-library "$repo/Sources/Comilla/MouthTracker.swift" \
        "$repo/ops/onnx/crop.swift" -o "$grid_dir/crop"
    crop_bin=$grid_dir/crop
fi

python3 - "$here/subset.json" "$here/references.jsonl" "$grid_dir" "$crop_bin" "$here/clips" <<'PY'
import json, subprocess, sys, urllib.request
from pathlib import Path

subset_path, refs_path, grid_dir, crop_bin, clips_dir = map(Path, sys.argv[1:])
subset = json.loads(subset_path.read_text(encoding="utf-8"))
refs = []
for line in refs_path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    refs.append(json.loads(line)["id"])
if refs != subset["clips"]:
    missing = set(subset["clips"]) ^ set(refs)
    raise SystemExit(f"references.jsonl ids do not match subset.json clips: {sorted(missing)}")

def check_sha256(path: Path, digest: str | None) -> None:
    if not digest:
        return
    got = subprocess.check_output(["shasum", "-a", "256", str(path)], text=True).split()[0]
    if got != digest:
        raise SystemExit(f"{path.name}: sha256 {got} != {digest}")


def fetch(url: str, dest: Path, expected: int | None = None, digest: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected is None or dest.stat().st_size == expected):
        print(f"have {dest.name} ({dest.stat().st_size} bytes)")
        check_sha256(dest, digest)
        return
    print(f"get {url}")
    part = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, part)
    if expected is not None and part.stat().st_size != expected:
        raise SystemExit(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected}")
    part.replace(dest)
    check_sha256(dest, digest)

speakers_needed = sorted({cid.split("_", 1)[0] for cid in refs})
for speaker in speakers_needed:
    meta = subset["zips"][speaker]
    zip_path = grid_dir / "source" / f"{speaker}.mpg_vcd.zip"
    fetch(meta["url"], zip_path, meta["bytes"], meta.get("sha256"))
    listed = subprocess.check_output(["unzip", "-Z", "-1", str(zip_path)], text=True)
    wanted = []
    for cid in refs:
        sp, utt = cid.split("_", 1)
        if sp != speaker:
            continue
        member = f"{speaker}/{utt}.mpg"
        if member not in listed:
            raise SystemExit(f"{zip_path.name} has no {member}")
        mpg = grid_dir / "mpg" / f"{cid}.mpg"
        if not mpg.is_file():
            wanted.append(member)
    if wanted:
        cmd = ["unzip", "-n", "-j", str(zip_path), *wanted, "-d", str(grid_dir / "mpg")]
        subprocess.check_call(cmd)
        for member in wanted:
            utt = Path(member).stem
            src = grid_dir / "mpg" / f"{utt}.mpg"
            dst = grid_dir / "mpg" / f"{speaker}_{utt}.mpg"
            if src != dst and src.is_file():
                src.replace(dst)

for cid in refs:
    mpg = grid_dir / "mpg" / f"{cid}.mpg"
    gray = clips_dir / f"{cid}.gray"
    cached = grid_dir / "crops" / f"{cid}.gray"
    if gray.is_file() and gray.stat().st_size % 7744 == 0 and gray.stat().st_size > 0:
        continue
    if cached.is_file() and cached.stat().st_size % 7744 == 0 and cached.stat().st_size > 0:
        gray.write_bytes(cached.read_bytes())
        print(f"clip {cid} from cache ({gray.stat().st_size} bytes)")
        continue
    if not mpg.is_file():
        raise SystemExit(f"missing source movie {mpg}")
    print(f"crop {cid}")
    subprocess.check_call([str(crop_bin), str(mpg), str(gray)])
    size = gray.stat().st_size
    if size % 7744 != 0 or size == 0:
        raise SystemExit(f"{gray.name}: {size} bytes is not a whole number of 88x88 frames")
print(f"clips: {clips_dir} ({len(refs)} files)")
PY

link_model() {
    local src=$1 dest=$2
    if [[ -f $src ]]; then
        ln -sfn "$src" "$here/models/$dest"
        echo "model $dest -> $src"
    fi
}

link_model "$onnx_dir/encoder_ctc.int8.onnx" encoder_ctc.int8.onnx
spike=/tmp/avsr-spike
if [[ ! -e $here/models/encoder_ctc.int8.onnx ]]; then
    link_model "$spike/lipread_ctc_comilla.int8.onnx" encoder_ctc.int8.onnx
fi

encoder_src=
if [[ -f $onnx_dir/encoder_ctc.int8.onnx ]]; then
    encoder_src=$onnx_dir/encoder_ctc.int8.onnx
elif [[ -f $spike/lipread_ctc_comilla.int8.onnx ]]; then
    encoder_src=$spike/lipread_ctc_comilla.int8.onnx
fi
if [[ -n $encoder_src ]]; then
    with_memory=$onnx_dir/encoder_ctc.int8.with_memory.onnx
    if [[ ! -f $with_memory ]]; then
        (cd "$repo/ops/onnx" && uv run python expose_memory.py --in "$encoder_src" --out "$with_memory")
    fi
    link_model "$with_memory" encoder_ctc.int8.with_memory.onnx
fi
if [[ -f $HOME/.cache/comilla-onnx/decoder_step.onnx ]]; then
    link_model "$HOME/.cache/comilla-onnx/decoder_step.onnx" decoder_step.onnx
fi
link_model "$onnx_dir/decoder_step.onnx" decoder_step.onnx
link_model "$onnx_dir/tokens.json" tokens.json
if [[ ! -e $here/models/tokens.json ]]; then
    link_model "$spike/tokens.json" tokens.json
fi
mlx=${COMILLA_EVAL_MLX_MODEL:-$HOME/Library/Application Support/Comilla/Models/english-v1/en}
link_model "${mlx}.safetensors" en.safetensors
link_model "${mlx}.txt" en.txt

n=$(find "$here/clips" -name '*.gray' | wc -l | tr -d ' ')
if [[ $n -lt 30 ]]; then
    echo "expected at least 30 .gray clips, found $n" >&2
    exit 1
fi
echo "ready: $here/clips ($n clips)"
