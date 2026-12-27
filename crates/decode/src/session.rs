//! The ONNX Runtime side: encoder+CTC session, optional attention decoder, and
//! the decode entry points.
//!
//! Encoder contract, matching `ops/onnx/README.md`: `video` float32
//! `[1, 1, T, 88, 88]` normalised mouth crops ((x / 255 - 0.421) / 0.165).
//! Outputs `log_probs` `[T, vocab]`. A graph passed through
//! `ops/onnx/expose_memory.py` also emits `memory` `[1, T, 768]`, the encoder
//! hidden state `decoder_step.onnx` attends to.
//!
//! `tokens.json` is a JSON array of strings with `<blank>` first and `<eos>` last.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use ort::{
    environment::Environment,
    session::{builder::AutoDevicePolicy, Session},
    value::{Tensor, TensorRef},
};

use crate::ctc::{self, BeamDecode, Search};
use crate::hybrid::{self, DecoderStep};

/// Side of one mouth crop, in pixels.
pub const SIDE: usize = 88;

/// Attention-decoder hidden size and layer count, matching `ops/onnx/export_decoder.py`.
pub const DECODER_DIM: usize = 768;
pub const DECODER_LAYERS: usize = 6;

fn cpu_session(env: &Environment, model: &Path) -> Result<Session> {
    // CPU only. ort 2.0's default auto-device policy on macOS registers
    // CoreML on Neural-Engine compute units, which runs this graph as
    // all-blank CTC (docs/decisions.md, ORT EP spike). The graph was gated
    // against onnxruntime's CPU EP (ops/onnx/regress.py).
    //
    // No intra-op thread pin: the M1.2 `with_intra_threads(1)` cost ~2x
    // encode latency on M4 (1212->565 ms at T=37) with identical output.
    Session::builder(env)?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(ort::Error::<()>::from)?
        .with_execution_providers([ort::ep::CPU::default().build()])
        .map_err(ort::Error::<()>::from)?
        .commit_from_file(model)
        .with_context(|| format!("loading {}", model.display()))
}

/// Encoder hidden state plus CTC log-probabilities from one forward pass.
pub struct Encode {
    pub log_probs: Vec<f32>,
    /// `[1, T, 768]` encoder memory, present when the graph exposes `memory`.
    pub memory: Option<Vec<f32>>,
}

/// Encoder+CTC model plus its token table, and optionally the attention-decoder
/// step graph used by hybrid beam.
pub struct Decoder {
    session: Session,
    output: String,
    memory_output: Option<String>,
    attention: Option<OnnxAttention>,
    /// Token strings, `<blank>` first and `<eos>` last.
    pub tokens: Vec<String>,
    /// Per-token personalization bonus in permille. Empty means stock decode.
    bonus: Vec<i32>,
}

impl Decoder {
    /// Load the encoder+CTC graph and the token table.
    ///
    /// `model` is the ONNX file (`encoder_ctc.int8.onnx` from `ops/onnx/`, or
    /// the `with_memory` sibling from `expose_memory.py`), `tokens` the matching
    /// `tokens.json`.
    pub fn load(model: &Path, tokens: &Path) -> Result<Self> {
        let env = comilla_ort_env::environment()?;
        let session = cpu_session(&env, model)?;
        let text =
            std::fs::read_to_string(tokens).with_context(|| format!("reading {}", tokens.display()))?;
        let tokens: Vec<String> = serde_json::from_str(&text).context("parsing tokens.json")?;
        ensure!(!tokens.is_empty(), "empty token table");
        ensure!(tokens[0] == "<blank>", "tokens.json must start with <blank>");
        let output = session
            .outputs()
            .iter()
            .find(|o| o.name() == "log_probs")
            .or_else(|| session.outputs().first())
            .map(|o| o.name().to_string())
            .context("the ONNX graph has no outputs")?;
        let memory_output = session
            .outputs()
            .iter()
            .find(|o| o.name() == "memory")
            .map(|o| o.name().to_string());
        Ok(Self {
            session,
            output,
            memory_output,
            attention: None,
            tokens,
            bonus: Vec::new(),
        })
    }

    /// Empty `bonus` is a stock decode. Phrase match ignores this, as in `Beam.h`.
    pub fn set_bonus(&mut self, bonus: Vec<i32>) {
        self.bonus = bonus;
    }

    fn search<'a>(&self, log_probs: &'a [f32], frames: usize) -> Search<'a> {
        let mut search = Search::new(log_probs, frames, self.tokens.len());
        if !self.bonus.is_empty() {
            search.bonus = self.bonus.clone();
        }
        search
    }

    /// Attach `decoder_step.onnx` so [`Self::hybrid`] can run.
    pub fn with_decoder(mut self, decoder: &Path) -> Result<Self> {
        self.attach_decoder(decoder)?;
        Ok(self)
    }

    /// Attach `decoder_step.onnx` onto an already-loaded encoder session.
    pub fn attach_decoder(&mut self, decoder: &Path) -> Result<()> {
        let env = comilla_ort_env::environment()?;
        let session = cpu_session(&env, decoder)?;
        ensure!(
            session.inputs().iter().any(|o| o.name() == "tokens"),
            "{} is not a decoder_step graph (missing tokens input)",
            decoder.display()
        );
        self.attention = Some(OnnxAttention::new(session, self.tokens.len()));
        Ok(())
    }

    pub fn has_memory_output(&self) -> bool {
        self.memory_output.is_some()
    }

    pub fn has_decoder(&self) -> bool {
        self.attention.is_some()
    }

    /// Run the encoder on normalised mouth crops.
    ///
    /// `video` is `frames * SIDE * SIDE` grayscale bytes already normalised as
    /// `(x / 255 - 0.421) / 0.165` and laid out row-major per frame — the same
    /// contract `Engine/Model.cpp` feeds MLX.
    pub fn encode(&mut self, video: &[f32], frames: usize) -> Result<Encode> {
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
        let log_probs = data.to_vec();
        let memory = if let Some(name) = &self.memory_output {
            let value = outputs.get(name.as_str()).context("missing memory output")?;
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .context("extracting memory")?;
            ensure!(
                shape.len() == 3
                    && shape[0] == 1
                    && shape[1] == frames as i64
                    && shape[2] == DECODER_DIM as i64,
                "unexpected memory shape {shape:?}"
            );
            Some(data.to_vec())
        } else {
            None
        };
        Ok(Encode { log_probs, memory })
    }

    /// Run the encoder and return only the CTC matrix.
    pub fn log_probs(&mut self, video: &[f32], frames: usize) -> Result<Vec<f32>> {
        Ok(self.encode(video, frames)?.log_probs)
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
    /// `Engine/main.cpp` rule (12 under 100 tokens, else 6). CTC-only.
    pub fn beam(&self, log_probs: &[f32], frames: usize, width: usize) -> BeamDecode {
        let search = self.search(log_probs, frames);
        let width = if width == 0 {
            ctc::default_width(self.tokens.len())
        } else {
            width
        };
        ctc::beam_decode(&search, width)
    }

    /// Beam decode straight to text. CTC-only.
    pub fn beam_text(&self, log_probs: &[f32], frames: usize, width: usize) -> String {
        let decode = self.beam(log_probs, frames, width);
        ctc::render(&self.tokens, &decode.ids, self.tokens.len() as i32 - 1)
    }

    /// Hybrid beam: `0.9 · decoder_step + 0.1 · CTC prefix`, matching
    /// `Engine/main.cpp`. Needs [`Self::attach_decoder`] and a `memory` tensor.
    pub fn hybrid(
        &mut self,
        log_probs: &[f32],
        frames: usize,
        width: usize,
        memory: &[f32],
    ) -> Result<BeamDecode> {
        let vocab = self.tokens.len();
        let mut search = Search::new(log_probs, frames, vocab);
        if !self.bonus.is_empty() {
            search.bonus = self.bonus.clone();
        }
        let att = self
            .attention
            .as_mut()
            .context("hybrid mode needs --decoder (decoder_step.onnx)")?;
        att.begin(memory, frames)?;
        let width = if width == 0 {
            ctc::default_width(vocab)
        } else {
            width
        };
        hybrid::beam_decode(&search, width, att)
    }

    /// Hybrid decode straight to text.
    pub fn hybrid_text(
        &mut self,
        log_probs: &[f32],
        frames: usize,
        width: usize,
        memory: &[f32],
    ) -> Result<String> {
        let decode = self.hybrid(log_probs, frames, width, memory)?;
        Ok(ctc::render(
            &self.tokens,
            &decode.ids,
            self.tokens.len() as i32 - 1,
        ))
    }

    /// Phrase-constrained decode, the `Search::match` port: returns the index
    /// of the matching phrase or -1. Phrases are token-id sequences, exactly
    /// like the `--phrases` pipe mode of `Engine/main.cpp`.
    pub fn match_phrase(&self, log_probs: &[f32], frames: usize, phrases: &[Vec<i32>]) -> i32 {
        let search = Search::new(log_probs, frames, self.tokens.len());
        search.r#match(phrases)
    }
}

/// `decoder_step.onnx` wrapper that keeps per-batch prefixes and layer caches
/// the way `Engine/Model.cpp` keeps `history`.
struct OnnxAttention {
    session: Session,
    vocab: usize,
    memory: Vec<f32>,
    frames: usize,
    prev_prefixes: Vec<Vec<i32>>,
    prev_caches: Vec<Vec<f32>>,
    prev_batch: usize,
    prev_len: usize,
}

impl OnnxAttention {
    fn new(session: Session, vocab: usize) -> Self {
        Self {
            session,
            vocab,
            memory: Vec::new(),
            frames: 0,
            prev_prefixes: Vec::new(),
            prev_caches: vec![Vec::new(); DECODER_LAYERS],
            prev_batch: 0,
            prev_len: 0,
        }
    }

    fn begin(&mut self, memory: &[f32], frames: usize) -> Result<()> {
        ensure!(
            memory.len() == frames * DECODER_DIM,
            "memory is {} floats, expected {} (1×T×{})",
            memory.len(),
            frames * DECODER_DIM,
            DECODER_DIM
        );
        self.memory = memory.to_vec();
        self.frames = frames;
        self.prev_prefixes.clear();
        for cache in &mut self.prev_caches {
            cache.clear();
        }
        self.prev_batch = 0;
        self.prev_len = 0;
        Ok(())
    }
}

impl DecoderStep for OnnxAttention {
    fn step(&mut self, tokens: &[i32], parents: &[usize], _position: usize) -> Result<Vec<f32>> {
        let batch = tokens.len();
        ensure!(batch == parents.len() && batch > 0, "tokens/parents mismatch");
        ensure!(self.frames > 0, "decoder step called before begin()");

        let prefixes: Vec<Vec<i32>> = if self.prev_len == 0 {
            tokens.iter().map(|&t| vec![t]).collect()
        } else {
            tokens
                .iter()
                .zip(parents)
                .map(|(&tok, &parent)| {
                    let mut prefix = self.prev_prefixes[parent].clone();
                    prefix.push(tok);
                    prefix
                })
                .collect()
        };
        let prefix_len = prefixes[0].len();
        let mut flat_tokens = Vec::with_capacity(batch * prefix_len);
        for prefix in &prefixes {
            ensure!(prefix.len() == prefix_len, "hybrid batch prefixes differ in length");
            flat_tokens.extend(prefix.iter().map(|&t| t as i64));
        }

        let token_t = Tensor::from_array(([batch, prefix_len], flat_tokens))?;
        let mut mem = Vec::with_capacity(batch * self.frames * DECODER_DIM);
        for _ in 0..batch {
            mem.extend_from_slice(&self.memory);
        }
        let memory_t = Tensor::from_array(([batch, self.frames, DECODER_DIM], mem))?;

        let cache_len = prefix_len.saturating_sub(1);
        let mut caches = Vec::with_capacity(DECODER_LAYERS);
        for layer in 0..DECODER_LAYERS {
            let mut data = vec![0f32; batch * cache_len * DECODER_DIM];
            if cache_len > 0 && self.prev_batch > 0 {
                let src = &self.prev_caches[layer];
                let row = self.prev_len * DECODER_DIM;
                for (i, &parent) in parents.iter().enumerate() {
                    let src_off = parent * row;
                    let dst_off = i * cache_len * DECODER_DIM;
                    data[dst_off..dst_off + cache_len * DECODER_DIM]
                        .copy_from_slice(&src[src_off..src_off + cache_len * DECODER_DIM]);
                }
            }
            caches.push(Tensor::from_array(([batch, cache_len, DECODER_DIM], data))?);
        }

        let [c0, c1, c2, c3, c4, c5] = match caches.try_into() {
            Ok(arr) => arr,
            Err(_) => anyhow::bail!("expected {DECODER_LAYERS} decoder caches"),
        };
        let outputs = self
            .session
            .run(ort::inputs![
                "tokens" => token_t,
                "memory" => memory_t,
                "cache_0" => c0,
                "cache_1" => c1,
                "cache_2" => c2,
                "cache_3" => c3,
                "cache_4" => c4,
                "cache_5" => c5
            ])
            .context("running decoder_step")?;

        let logp_v = outputs.get("logp").context("decoder_step missing logp")?;
        let (shape, data) = logp_v
            .try_extract_tensor::<f32>()
            .context("extracting logp")?;
        ensure!(
            shape.len() == 2 && shape[0] == batch as i64 && shape[1] == self.vocab as i64,
            "unexpected logp shape {shape:?}"
        );
        let logp = data.to_vec();

        let mut new_caches = vec![Vec::new(); DECODER_LAYERS];
        for layer in 0..DECODER_LAYERS {
            let name = format!("new_cache_{layer}");
            let value = outputs
                .get(name.as_str())
                .with_context(|| format!("decoder_step missing {name}"))?;
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .with_context(|| format!("extracting {name}"))?;
            ensure!(
                shape.len() == 3
                    && shape[0] == batch as i64
                    && shape[1] == prefix_len as i64
                    && shape[2] == DECODER_DIM as i64,
                "unexpected {name} shape {shape:?}"
            );
            new_caches[layer] = data.to_vec();
        }

        self.prev_prefixes = prefixes;
        self.prev_caches = new_caches;
        self.prev_batch = batch;
        self.prev_len = prefix_len;
        Ok(logp)
    }
}
