"""Shared pieces of the ONNX pipeline: pinned downloads, the upstream network and the model.

The pipeline works on the *published* checkpoint (the SafeTensors file in Resources/English.json),
not on the packed file the Mac app loads. The packer fuses every batch norm into its convolution,
casts to FP16 and moves the axes around, which is fine for MLX but leaves nothing for an exporter
to recognise.

The network definition comes from the upstream Auto-AVSR repository, pinned to the same commit
that Resources/English.json pins for the token table. It is Apache-2.0 and is fetched, never
vendored.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / "Resources/English.json").read_text())

# Where the checkpoints, the upstream checkout and the ONNX files live. Override with
# COMILLA_ONNX_DIR; keep it off the internal disk if it is short.
OUT = Path(os.environ.get("COMILLA_ONNX_DIR", "~/.cache/comilla-onnx")).expanduser()

# Upstream network definition (Apache-2.0). The commit is the one Resources/English.json uses
# for the token table, so the vocabulary and the model come from the same tree.
UPSTREAM = "https://github.com/mpc001/auto_avsr"
UPSTREAM_COMMIT = "182b62837773ab01052d4ac21ef1d2203ea7d267"

# Names differ between the published checkpoint and the upstream module tree. The published file
# prefixes everything with "vsr."; the upstream tree calls the video front-end "frontend" and the
# 512 -> 768 projection "proj_encoder".
PREFIX = "vsr."
RENAMES = (("encoder.frontend.", "frontend."), ("encoder.embed.0.", "proj_encoder."))

# The relative-position table of the encoder holds 2 * 5000 - 1 rows. Only the rows within the
# longest accepted window are ever read, so the rest is dropped before exporting.
UPSTREAM_POSITION_ROWS = 9999


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pinned(key, name):
    """Return a file from Resources/English.json, downloading it once into the cache."""
    entry = MANIFEST[key]
    path = OUT / "downloads" / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        print(f"downloading {name}", file=sys.stderr)
        urllib.request.urlretrieve(entry["url"], part)
        part.replace(path)
    if sha256(path) != entry["sha"]:
        raise SystemExit(f"wrong SHA-256 for {path}; remove it and retry")
    return path


def upstream_name(key):
    """Map a published checkpoint name to the upstream module name."""
    if not key.startswith(PREFIX):
        raise ValueError(f"'{key}' is not in the published layout (no '{PREFIX}' prefix). "
                         "The packed en.safetensors cannot be exported: it has fused norms and "
                         "FP16 weights.")
    key = key[len(PREFIX):]
    for old, new in RENAMES:
        if key.startswith(old):
            return new + key[len(old):]
    return key


def token_list(units):
    """The token table: blank, then the unigram pieces, then end of sentence.

    The unit file has one 'piece index' row per piece and leaves out the blank and the end
    marker, exactly like the packer in Engine/Pack.cpp expects.
    """
    pieces = [line.split()[0] for line in units.splitlines() if line.strip()]
    return ["<blank>", *pieces, "<eos>"]


def upstream():
    """Fetch the upstream network definition and put it on the import path."""
    source = OUT / "auto_avsr"

    def git(*arguments):
        return subprocess.run(["git", "-C", source, *arguments], check=True,
                              capture_output=True, text=True).stdout

    if not (source / "espnet").is_dir():
        source.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", UPSTREAM, UPSTREAM_COMMIT)
        git("checkout", "-q", "FETCH_HEAD")
    head = git("rev-parse", "HEAD").strip()
    if head != UPSTREAM_COMMIT or git("status", "--porcelain", "-uno").strip():
        raise SystemExit(f"{source} is not a clean checkout of {UPSTREAM_COMMIT}; remove it and retry")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    return source


def load_network():
    """The converted checkpoint as the upstream E2E module, in eval mode."""
    import torch

    config = json.loads((OUT / "model.json").read_text())
    upstream()
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

    network = E2E(config["vocab_size"], "video")
    state = torch.load(OUT / "model.pth", map_location="cpu", weights_only=True)
    missing, unexpected = network.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"the checkpoint does not fit the network: {missing} missing, "
                         f"{unexpected} unexpected")
    return network.eval()


def load_model(max_frames=500, network=None):
    """The converted checkpoint as one module.

    Input: video (1, 1, T, 88, 88) float32, normalised mouth crops. Output: log-probabilities
    (T, vocabulary).

    ``network`` is an already-loaded upstream E2E module. The default loads the published
    checkpoint; a trained checkpoint passes its own so the graph is the trained model.
    """
    import torch

    network = load_network() if network is None else network.eval()

    encoder = network.encoder
    table = encoder.embed[0].pe
    if table is None or table.shape[1] != UPSTREAM_POSITION_ROWS:
        raise SystemExit("unexpected relative-position table in the network")
    # Keep only the rows the longest window can reach. The centre row keeps its place, so the
    # relative positions the attention sees are unchanged.
    centre = table.shape[1] // 2
    encoder.embed[0].pe = table[:, centre - max_frames + 1:centre + max_frames].contiguous()

    class EncoderCTC(torch.nn.Module):
        """The encoder and the CTC head: everything the decoder needs, nothing else."""

        def __init__(self):
            super().__init__()
            self.frontend = network.frontend
            self.proj_encoder = network.proj_encoder
            self.encoder = encoder
            self.ctc_lo = network.ctc.ctc_lo

        def forward(self, video):
            return torch.log_softmax(self.ctc_lo(self.encode(video)), dim=-1)[0]

        def encode(self, video):
            # The upstream front-end reads (batch, time, channel, height, width).
            features = self.proj_encoder(self.frontend(video.transpose(1, 2)))
            return self.encoder(features, None)[0]

    return EncoderCTC().eval()


# The decoder's absolute-position table ships with 5000 rows; beam outputs never come close.
# Trim it like the encoder's table so it does not ride along at full size.
DECODER_POSITION_ROWS = 5000
DECODER_MAX_OUTPUT = 500


def load_decoder(max_output=DECODER_MAX_OUTPUT):
    """The upstream attention decoder module, in eval mode, with a trimmed position table.

    The published checkpoint carries the full decoder (vsr.decoder.*), not just the CTC head;
    see docs/decisions.md for what that means for the decode tiers.
    """
    network = load_network()
    pe = network.decoder.embed[1].pe
    if pe is None or pe.shape[1] != DECODER_POSITION_ROWS:
        raise SystemExit("unexpected absolute-position table in the decoder")
    if max_output > DECODER_POSITION_ROWS:
        raise SystemExit(f"decoder outputs are capped at {DECODER_POSITION_ROWS} tokens")
    network.decoder.embed[1].pe = pe[:, :max_output].contiguous()
    return network.decoder
