//! Command-line decoder: raw 88x88 mouth crops in, text out.
//!
//!     comilla-decode --model encoder_ctc.int8.onnx --tokens tokens.json \
//!         --input crops.u8 [--mode greedy|beam|hybrid|phrase] \
//!         [--decoder decoder_step.onnx] [--phrases phrases.txt] [--ids]
//!
//! `crops.u8` is the `MouthFrame.gray` stream written back to back: 7744 bytes
//! per frame, no header. Frames are normalised here as
//! `(x / 255 - 0.421) / 0.165`, the same contract the Swift engine feeds MLX.
//! This is the backend shape the eval harness expects (`docs/eval-plan.md`:
//! the model runs as a subprocess).
//!
//! `--eval` keeps the transcript on stdout and writes one `COMILLA_EVAL {…}`
//! line on stderr (argmax, encode latency, T=37/73/151 window times). Hybrid
//! mode also reports `decode_ms`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use comilla_decode::ctc;
use comilla_decode::session::{Decoder, SIDE};

struct Args {
    model: PathBuf,
    tokens: PathBuf,
    decoder: Option<PathBuf>,
    input: PathBuf,
    mode: String,
    phrases: Option<PathBuf>,
    ids: bool,
    eval: bool,
    width: usize,
}

fn parse_args() -> Result<Args> {
    let mut args = Args {
        model: PathBuf::new(),
        tokens: PathBuf::new(),
        decoder: None,
        input: PathBuf::new(),
        mode: "beam".to_string(),
        phrases: None,
        ids: false,
        eval: false,
        width: 0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value =
            |name: &str| -> Result<String> { it.next().with_context(|| format!("{name} needs a value")) };
        match flag.as_str() {
            "--model" => args.model = PathBuf::from(value("--model")?),
            "--tokens" => args.tokens = PathBuf::from(value("--tokens")?),
            "--decoder" => args.decoder = Some(PathBuf::from(value("--decoder")?)),
            "--input" => args.input = PathBuf::from(value("--input")?),
            "--mode" => args.mode = value("--mode")?,
            "--phrases" => args.phrases = Some(PathBuf::from(value("--phrases")?)),
            "--width" => args.width = value("--width")?.parse().context("--width is not a number")?,
            "--ids" => args.ids = true,
            "--eval" => args.eval = true,
            "-h" | "--help" => {
                println!(
                    "{}",
                    include_str!("decode.rs")
                        .lines()
                        .take(8)
                        .collect::<Vec<_>>()
                        .join("\n")
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument {other}"),
        }
    }
    if args.model.as_os_str().is_empty()
        || args.tokens.as_os_str().is_empty()
        || args.input.as_os_str().is_empty()
    {
        bail!("--model, --tokens and --input are required");
    }
    Ok(args)
}

fn main() -> Result<ExitCode> {
    let args = parse_args()?;
    let raw = std::fs::read(&args.input).context("reading input crops")?;
    anyhow::ensure!(
        raw.len() % (SIDE * SIDE) == 0 && !raw.is_empty(),
        "input is not a whole number of {SIDE}x{SIDE} frames"
    );
    let frames = raw.len() / (SIDE * SIDE);
    // (x / 255 - 0.421) / 0.165, the normalisation the app applies before MLX.
    let video: Vec<f32> = raw
        .iter()
        .map(|&px| (px as f32 / 255.0 - 0.421) / 0.165)
        .collect();

    let mut decoder = Decoder::load(&args.model, &args.tokens)?;
    if let Some(path) = &args.decoder {
        decoder.attach_decoder(path)?;
    }
    let encode_started = Instant::now();
    let encoded = decoder.encode(&video, frames)?;
    let encode_ms = encode_started.elapsed().as_secs_f64() * 1000.0;
    let log_probs = encoded.log_probs;
    let memory = encoded.memory;

    let mut decode_ms = None;
    let text_or_ids = match args.mode.as_str() {
        "greedy" => {
            let ids = decoder.greedy(&log_probs, frames);
            if args.ids {
                ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" ")
            } else {
                decoder.greedy_text(&log_probs, frames)
            }
        }
        "beam" => {
            let decode = decoder.beam(&log_probs, frames, args.width);
            if args.ids {
                decode
                    .ids
                    .iter()
                    .map(i32::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                comilla_decode::ctc::render(
                    &decoder.tokens,
                    &decode.ids,
                    decoder.tokens.len() as i32 - 1,
                )
            }
        }
        "hybrid" => {
            let memory = memory.as_ref().context(
                "hybrid mode needs encoder memory: run ops/onnx/expose_memory.py on the encoder graph",
            )?;
            anyhow::ensure!(
                decoder.has_decoder(),
                "hybrid mode needs --decoder decoder_step.onnx"
            );
            let started = Instant::now();
            let decode = decoder.hybrid(&log_probs, frames, args.width, memory)?;
            decode_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            if args.ids {
                decode
                    .ids
                    .iter()
                    .map(i32::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                comilla_decode::ctc::render(
                    &decoder.tokens,
                    &decode.ids,
                    decoder.tokens.len() as i32 - 1,
                )
            }
        }
        "phrase" => {
            let path = args.phrases.context("--mode phrase needs --phrases")?;
            let text = std::fs::read_to_string(&path).context("reading phrases")?;
            let vocab = decoder.tokens.len() as i32;
            let mut phrases = Vec::new();
            for line in text.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let ids: Vec<i32> = line
                    .split_whitespace()
                    .map(|s| s.parse::<i32>())
                    .collect::<Result<_, _>>()
                    .context("phrase line is not token ids")?;
                if ids.iter().any(|&id| id < 2 || id >= vocab - 1) {
                    bail!("phrase id out of range in {}", path.display());
                }
                phrases.push(ids);
            }
            anyhow::ensure!(!phrases.is_empty(), "no phrases given");
            decoder.match_phrase(&log_probs, frames, &phrases).to_string()
        }
        other => bail!("unknown mode {other} (greedy, beam, hybrid, phrase)"),
    };

    if args.eval {
        write_eval_sidecar(
            &mut decoder,
            &video,
            frames,
            &log_probs,
            encode_ms,
            decode_ms,
            &args.mode,
        )?;
    }
    println!("{text_or_ids}");
    Ok(ExitCode::SUCCESS)
}

/// One JSON line on stderr for the eval harness. Stdout stays a transcript.
fn write_eval_sidecar(
    decoder: &mut Decoder,
    video: &[f32],
    frames: usize,
    log_probs: &[f32],
    encode_ms: f64,
    decode_ms: Option<f64>,
    mode: &str,
) -> Result<()> {
    let vocab = decoder.tokens.len();
    let argmax = ctc::argmax_ids(log_probs, frames, vocab);
    let greedy = decoder.greedy_text(log_probs, frames);
    let mut window = serde_json::Map::new();
    for t in [37usize, 73, 151] {
        if frames >= t {
            let prefix = &video[..t * SIDE * SIDE];
            let started = Instant::now();
            decoder
                .log_probs(prefix, t)
                .with_context(|| format!("encode window T={t}"))?;
            window.insert(
                t.to_string(),
                serde_json::json!((started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0),
            );
        }
    }
    let mut payload = serde_json::json!({
        "runtime": "onnx",
        "research_only": true,
        "frames": frames,
        "encode_ms": (encode_ms * 10.0).round() / 10.0,
        "argmax": argmax,
        "greedy_text": greedy,
        "window_latency_ms": window,
        "empty": greedy.trim().is_empty(),
        "mode": mode,
    });
    if let Some(ms) = decode_ms {
        payload["decode_ms"] = serde_json::json!((ms * 10.0).round() / 10.0);
    }
    eprintln!("COMILLA_EVAL {payload}");
    Ok(())
}
