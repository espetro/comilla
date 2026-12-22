//! The ONNX Runtime side: encoder+CTC session and the decode entry points.
//!
//! Contract, matching `ops/onnx/README.md`: the graph takes `video`, float32
//! `[1, 1, T, 88, 88]` normalised mouth crops ((x / 255 - 0.421) / 0.165), and
//! returns log-probabilities `[T, vocab]`. `tokens.json` is a JSON array of
//! strings with `<blank>` first and `<eos>` last.

use std::path::Path;
use std::sync::Mutex;

use anyhow::{ensure, Context, Result};
use ort::{
    environment::Environment,
    session::{builder::AutoDevicePolicy, Session},
    value::TensorRef,
};

use crate::ctc::{self, BeamDecode, Search};

/// Side of one mouth crop, in pixels.
pub const SIDE: usize = 88;

/// ONNX Runtime allows one environment per process, so every [`Decoder`]
/// shares this one. Telemetry is off: nothing about the user's video may
/// leave the device.
fn environment() -> Result<Environment> {
    static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut shared = ENVIRONMENT
        .lock()
        .map_err(|_| anyhow::anyhow!("environment lock poisoned"))?;
    if shared.is_none() {
        *shared = Some(ort::init().with_telemetry(false).build()?);
    }
    shared.clone().context("no ONNX Runtime environment")
}

/// Encoder+CTC model plus its token table.
pub struct Decoder {
    session: Session,
    output: String,
    /// Token strings, `<blank>` first and `<eos>` last.
    pub tokens: Vec<String>,
}

impl Decoder {
    /// Load the encoder+CTC graph and the token table.
    ///
    /// `model` is the ONNX file (`encoder_ctc.int8.onnx` from `ops/onnx/`),
    /// `tokens` the matching `tokens.json`.
    pub fn load(model: &Path, tokens: &Path) -> Result<Self> {
        let env = environment()?;
        // CPU only. ort 2.0's default auto-device policy on macOS registers
        // CoreML, which runs this int8 graph as all-blank CTC. The graph was
        // gated against onnxruntime's CPU EP (ops/onnx/regress.py).
        let session = Session::builder(&env)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(ort::Error::<()>::from)?
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(ort::Error::<()>::from)?
            .with_intra_threads(1)
            .map_err(ort::Error::<()>::from)?
            .commit_from_file(model)
            .with_context(|| format!("loading {}", model.display()))?;
        let text =
            std::fs::read_to_string(tokens).with_context(|| format!("reading {}", tokens.display()))?;
        let tokens: Vec<String> = serde_json::from_str(&text).context("parsing tokens.json")?;
        ensure!(!tokens.is_empty(), "empty token table");
        ensure!(tokens[0] == "<blank>", "tokens.json must start with <blank>");
        let output = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .context("the ONNX graph has no outputs")?;
        Ok(Self {
            session,
            output,
            tokens,
        })
    }

    /// Run the encoder on normalised mouth crops.
    ///
    /// `video` is `frames * SIDE * SIDE` grayscale bytes already normalised as
    /// `(x / 255 - 0.421) / 0.165` and laid out row-major per frame — the same
    /// contract `Engine/Model.cpp` feeds MLX. Returns the CTC log-probability
    /// matrix as a flat `[frames, vocab]` row-major slice.
    pub fn log_probs(&mut self, video: &[f32], frames: usize) -> Result<Vec<f32>> {
        ensure!(
            video.len() == frames * SIDE * SIDE,
            "expected {} crop bytes, got {}",
            frames * SIDE * SIDE,
            video.len()
        );
        ensure!(frames > 0 && frames <= 500, "frames must be in 1..=500");
        let input = TensorRef::from_array_view(([1usize, 1, frames, SIDE, SIDE], video))?;
        let outputs = self
            .session
            .run(ort::inputs!["video" => input])
            .context("running the encoder")?;
        let value = outputs.get(self.output.as_str()).unwrap_or(&outputs[0]);
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .context("extracting log_probs")?;
        ensure!(
            shape.len() == 2 && shape[0] == frames as i64 && shape[1] == self.tokens.len() as i64,
            "unexpected log_probs shape {shape:?}"
        );
        Ok(data.to_vec())
    }

    /// Greedy CTC decode of a log-probability matrix: returns token ids.
    pub fn greedy(&self, log_probs: &[f32], frames: usize) -> Vec<i32> {
        ctc::greedy_ids(log_probs, frames, self.tokens.len())
    }

    /// Greedy decode straight to text.
    pub fn greedy_text(&self, log_probs: &[f32], frames: usize) -> String {
        let ids = self.greedy(log_probs, frames);
        ctc::render(&self.tokens, &ids, self.tokens.len() as i32 - 1)
    }

    /// Beam decode of a log-probability matrix. `width` of 0 selects the
    /// `Engine/main.cpp` rule (12 under 100 tokens, else 6).
    pub fn beam(&self, log_probs: &[f32], frames: usize, width: usize) -> BeamDecode {
        let search = Search::new(log_probs, frames, self.tokens.len());
        let width = if width == 0 {
            ctc::default_width(self.tokens.len())
        } else {
            width
        };
        ctc::beam_decode(&search, width)
    }

    /// Beam decode straight to text.
    pub fn beam_text(&self, log_probs: &[f32], frames: usize, width: usize) -> String {
        let decode = self.beam(log_probs, frames, width);
        ctc::render(&self.tokens, &decode.ids, self.tokens.len() as i32 - 1)
    }

    /// Phrase-constrained decode, the `Search::match` port: returns the index
    /// of the matching phrase or -1. Phrases are token-id sequences, exactly
    /// like the `--phrases` pipe mode of `Engine/main.cpp`.
    pub fn match_phrase(&self, log_probs: &[f32], frames: usize, phrases: &[Vec<i32>]) -> i32 {
        let search = Search::new(log_probs, frames, self.tokens.len());
        search.r#match(phrases)
    }
}
