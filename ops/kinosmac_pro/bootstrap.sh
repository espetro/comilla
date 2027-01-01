#!/bin/sh
# Probe + sparse clone on kinosmac-pro. No brew/pip/mise installs, no Orca project add.
set -eu
CLONE_DIR="${CLONE_DIR:-/tmp/comilla-crop}"
REPO_URL="${REPO_URL:-git@github.com:espetro/comilla.git}"
BRANCH="${BRANCH:-spike/kinosmac-pro-miner}"

fail() { printf 'bootstrap: %s\n' "$1" >&2; exit 1; }

command -v git >/dev/null || fail "git missing"
command -v uv >/dev/null || fail "uv missing"
command -v ffmpeg >/dev/null || fail "ffmpeg missing"
command -v python3 >/dev/null || fail "python3 missing"
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libsvtav1 || fail "ffmpeg lacks libsvtav1"
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q flac || fail "ffmpeg lacks flac"

python3 - <<'PY'
import os, shutil, sys
mem = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
if mem < 6 * 1024 ** 3:
    sys.exit("bootstrap: host has under 6 GiB RAM")
free = shutil.disk_usage("/").free
if free < 4 * 1024 ** 3:
    sys.exit("bootstrap: under 4 GiB free disk")
print(f"ram_bytes={mem} disk_free={free}")
PY

if [ ! -d "$CLONE_DIR/.git" ]; then
  git clone --filter=blob:none --sparse --branch "$BRANCH" --single-branch "$REPO_URL" "$CLONE_DIR"
  git -C "$CLONE_DIR" sparse-checkout init --no-cone
  git -C "$CLONE_DIR" sparse-checkout set /tools/vsr_data /docs/provenance-register.md /ops/kinosmac_pro
else
  git -C "$CLONE_DIR" fetch --filter=blob:none origin "$BRANCH"
  git -C "$CLONE_DIR" checkout "$BRANCH"
  git -C "$CLONE_DIR" pull --ff-only origin "$BRANCH"
  git -C "$CLONE_DIR" sparse-checkout init --no-cone
  git -C "$CLONE_DIR" sparse-checkout set /tools/vsr_data /docs/provenance-register.md /ops/kinosmac_pro
fi

printf 'clone=%s rev=%s\n' "$CLONE_DIR" "$(git -C "$CLONE_DIR" rev-parse --short HEAD)"
