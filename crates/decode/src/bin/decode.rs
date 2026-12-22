//! Command-line decoder: raw 88x88 mouth crops in, text out.
//!
//!     comilla-decode --model encoder_ctc.int8.onnx --tokens tokens.json \
//!         --input crops.u8 [--mode greedy|beam|phrase] [--phrases phrases.txt] [--ids]
//!
//! `crops.u8` is the `MouthFrame.gray` stream written back to back: 7744 bytes
//! per frame, no header. Frames are normalised here as
//! `(x / 255 - 0.421) / 0.165`, the same contract the Swift engine feeds MLX.
//! This is the backend shape the eval harness expects (`docs/eval-plan.md`:
//! the model runs as a subprocess).

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use comilla_decode::session::{Decoder, SIDE};

struct Args {
    model: PathBuf,
    tokens: PathBuf,
    input: PathBuf,
    mode: String,
    phrases: Option<PathBuf>,
    ids: bool,
    width: usize,
}

fn parse_args() -> Result<Args> {
    let mut args = Args {
        model: PathBuf::new(),
        tokens: PathBuf::new(),
        input: PathBuf::new(),
        mode: "beam".to_string(),
        phrases: None,
        ids: false,
        width: 0,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value =
            |name: &str| -> Result<String> { it.next().with_context(|| format!("{name} needs a value")) };
        match flag.as_str() {
            "--model" => args.model = PathBuf::from(value("--model")?),
            "--tokens" => args.tokens = PathBuf::from(value("--tokens")?),
            "--input" => args.input = PathBuf::from(value("--input")?),
            "--mode" => args.mode = value("--mode")?,
            "--phrases" => args.phrases = Some(PathBuf::from(value("--phrases")?)),
            "--width" => args.width = value("--width")?.parse().context("--width is not a number")?,
            "--ids" => args.ids = true,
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
    let log_probs = decoder.log_probs(&video, frames)?;

    match args.mode.as_str() {
        "greedy" => {
            let ids = decoder.greedy(&log_probs, frames);
            if args.ids {
                println!("{}", ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" "));
            } else {
                println!("{}", decoder.greedy_text(&log_probs, frames));
            }
        }
        "beam" => {
            let decode = decoder.beam(&log_probs, frames, args.width);
            if args.ids {
                println!(
                    "{}",
                    decode
                        .ids
                        .iter()
                        .map(i32::to_string)
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            } else {
                println!(
                    "{}",
                    comilla_decode::ctc::render(
                        &decoder.tokens,
                        &decode.ids,
                        decoder.tokens.len() as i32 - 1
                    )
                );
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
            println!("{}", decoder.match_phrase(&log_probs, frames, &phrases));
        }
        other => bail!("unknown mode {other} (greedy, beam, phrase)"),
    }
    Ok(ExitCode::SUCCESS)
}
