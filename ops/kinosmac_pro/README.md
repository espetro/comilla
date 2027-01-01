# kinosmac-pro overflow crop

Overflow **crop** host only. Thin transfer units, not a dataset mirror.

- Machine: M1 8 GiB, Orca environment `kinosmac-pro` (`ws://kinosmac-pro.tail876c20.ts.net:6800`).
- sshd is refused inbound. Do not `rsync` CAS, GRID, AMI closeups, or source trees.
- Cap 2 MediaPipe workers (`~/rules/harvest.md`).
- comilla is not an Orca project there; do not add one from an agent (user-level config).
- Long jobs: Orca worker on that environment, or a coordinate job after coordinate is installed. Never `nohup`.

## Transfer unit

One directory of already-cut **AV1+FLAC** `.mkv` sections plus `manifest.jsonl`.
`crop_video.py` writes 96×96 grayscale AV1 `.mp4` and 16 kHz mono `.flac`.
That crop tree is the only thing that should come back.

```
UNIT/
  REGISTER.md          pack-local gate (Fixture for the synthetic smoke)
  manifest.jsonl       crop_video rows, relative video_path
  sections/<id>.mkv    libsvtav1 crf30 preset8 + flac 16 kHz mono
  unit.json            byte count and codec
```

Synthetic smoke is a few hundred KiB. Production packs must stay a few MB; `import-mkv` refuses over 8 MiB.

## Shortest path (no ssh)

1. From kinosmac, open a terminal in the existing `_own` workspace on pro (comilla is not registered there):

```sh
orca terminal create --environment kinosmac-pro \
  --worktree 'id:036a65fd-0640-4d8f-8ced-449a7a87c3d6::/Users/josocjoq/Documents/prjcts/_own' \
  --title vsr-pro-crop --json
```

2. On that terminal, sparse-clone. Until this branch is on origin, use `BRANCH=espetro/ami-pose-ingest` and skip `ops/kinosmac_pro`. After a push:

```sh
export CLONE_DIR=/tmp/comilla-crop
export BRANCH=spike/kinosmac-pro-miner
export REPO_URL=git@github.com:espetro/comilla.git
# first time, clone by hand so bootstrap.sh exists:
git clone --filter=blob:none --sparse --branch "$BRANCH" --single-branch \
  "$REPO_URL" "$CLONE_DIR"
git -C "$CLONE_DIR" sparse-checkout init --no-cone
git -C "$CLONE_DIR" sparse-checkout set tools/vsr_data docs/provenance-register.md ops/kinosmac_pro
sh "$CLONE_DIR/ops/kinosmac_pro/bootstrap.sh"
```

3. Build the unit **on pro** so no video crosses the tailnet:

```sh
uv run --no-project --python 3.12 "$CLONE_DIR/ops/kinosmac_pro/pack_unit.py" \
  make-synthetic /tmp/vsr-pro-unit --tar /tmp/vsr-pro-unit.tar.gz
```

4. Crop in the same Orca terminal (foreground):

```sh
CLONE_DIR=/tmp/comilla-crop UNIT_DIR=/tmp/vsr-pro-unit CROP_DIR=/tmp/vsr-pro-crops \
  sh "$CLONE_DIR/ops/kinosmac_pro/run_crop.sh"
```

5. Seal the pull-back and ship it without inbound ssh. Preferred: another Orca terminal `cat`/`tar -t` check, then `gh gist` or a one-shot `python3 -m http.server` on **pro** that kinosmac curls over Tailscale (`100.65.247.71`). Taildrop (`tailscale file cp`) if both sides have it. Do not start a durable file server.

## Coordinator placement

A dispatched worker must not `orca orchestration worker-start --on kinosmac-pro`.
The coordinator places a crop worker with `--on kinosmac-pro` against a **ready git project on that server**. Until comilla is registered there, use a terminal on the `_own` folder workspace, or register the project as a human.

Installed agent CLIs on pro (2027-01-01): claude, claude-agent-teams, codex, opencode, opencode2, antigravity, crush, freebuff, kimi, hermes, devin, jcode. `coordinate` was missing; do not install it from an agent.

## What this is not

No EchoMimic, Wan, GPU, dataset mirror, or kinosmac `cpu-crop` interference.
AMI closeups stay on the ingest machine; `ingest_ami.py cut` already emits the same AV1+FLAC `.mkv` that `import-mkv` accepts.
