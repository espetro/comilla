# Lipread pipe protocol v2

The Swift app talks to the bundled `lipread` helper over a private stdin/stdout pipe. This is the framing both sides use. Decode scoring is unchanged.

## Streams

| Stream | Content |
| --- | --- |
| stdin | Binary framing described below. The helper reads until stdin closes. |
| stdout | One UTF-8 text line per window, terminated by `\n`. That line is the transcript, or a decimal phrase index in `--phrases` mode. The app must not parse it as anything else. |
| stderr | Diagnostics only. The app copies this into a bounded ring for logs. It never joins the transcript path. |

`--pack`, `--import` and `--eval` do not use this pipe. They take paths on argv and return. `--eval <model> <crops.gray>` is the M1.4 harness entry: one transcript line on stdout and one `COMILLA_EVAL` JSON line on stderr.

## Header

Every dictation session starts with six bytes, then the optional mode text, then windows.

```
offset  size  value
0       4     magic  "CMLP"  (43 4D 4C 50)
4       2     version  uint16 little-endian, must be 2
```

A missing header, a magic that is not `CMLP`, or a version other than 2 is a protocol error: one line on stderr (`protocol: …`) and exit 2.

v1 sent a phrases/bonus text header or a raw frame count first. The helper does not read that layout. The Swift helper is the only client and always writes v2.

Closing stdin immediately after the six bytes is how `Recognizer.prepare` warms the helper: the model loads, the header is accepted, no window arrives, the process exits 0.

## Mode text

argv still selects the mode. After the six-byte header:

- Default (free dictation): no text. Windows follow immediately.
- `--phrases`: one line of token ids per saved phrase, then a blank line. Private phrase text stays in the app.
- `--bonus`: one `id permille` line per weighted token, then a blank line. Same rules as `Engine/Bonus.h`.

## Windows

Each window is:

```
uint32 little-endian frame count. High bit set means a draft (partial utterance).
count × 88 × 88 bytes of grayscale mouth crops, row-major, one frame after another.
```

`count` with the high bit cleared must be in 1…400. The helper writes one stdout line and then waits for the next window. A short read is exit 2.

## Helper stderr

Typical lines:

- `protocol: missing header`
- `protocol: expected magic CMLP`
- `protocol: unsupported version N (want 2)`
- `protocol: truncated version`
- `protocol: frame count N is out of range`
- `Recognition failed: …` (exceptions while loading or running the model)

The Swift `Session` drains this pipe into a 64 KiB ring (`StderrRing`) and prints the contents to the app log when a read fails. The thrown error is still `Recognizer.Failure.engine`, with no diagnostic text attached, so a log line cannot become typed text.

## Persistent helper

The helper already stays up for every window of one dictation (`Session` writes several windows into one process). Spawning once per dictation versus keeping a warm process across dictations is still unmeasured. Measure before changing it.

## ONNX path

`crates/decode` is the future ONNX backend. It is a file-in/text-out CLI today (`docs/eval-plan.md`). When it becomes a pipe helper it must speak this framing. The Mac app stays on the MLX `lipread` binary until the M1.4 parity gate.
