//! Parity tests: the Rust decoder against the C++ `Engine/Beam.h` reference.
//!
//! `beamref.cpp` (compiled here with clang++, like `Tests/BeamTests.cpp`) reads
//! a CTC log-probability matrix and prints decodes as token ids. The Rust side
//! runs the same matrices through [`comilla_decode::ctc`] and the outputs must
//! be identical.

use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use comilla_decode::ctc::{self, Search};
use comilla_decode::hybrid::{self, StubDecoder};

/// Compiles `beamref.cpp` once. `None` when `clang++` is not on PATH so
/// `cargo test` still passes on Windows CI; unit tests in `ctc`/`hybrid` cover
/// the Rust side. A present-but-failing compile is still an error.
fn beamref() -> Option<&'static Path> {
    static BIN: OnceLock<Option<PathBuf>> = OnceLock::new();
    BIN.get_or_init(|| {
        let out_dir = std::env::var("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        std::fs::create_dir_all(&out_dir).expect("temp dir");
        let bin = out_dir.join("beamref");
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cpp/beamref.cpp");
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Engine");
        let status = match Command::new("clang++")
            .arg("-std=c++20")
            .arg("-O2")
            // The Windows runner's MSVC STL asks for a newer Clang than the runner ships.
            .args(cfg!(windows).then_some("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"))
            .arg("-I")
            .arg(&engine)
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .status()
        {
            Ok(status) => status,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                eprintln!("skipping C++ parity: clang++ is not on PATH");
                return None;
            }
            Err(err) => panic!("clang++ is required for the parity tests: {err}"),
        };
        assert!(status.success(), "beamref.cpp failed to compile");
        Some(bin)
    })
    .as_deref()
}

/// Deterministic PRNG (SplitMix64) so the synthetic matrices are stable.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Standard-normal-ish via sum of uniforms.
    fn normal(&mut self) -> f32 {
        (0..12).map(|_| self.unit()).sum::<f32>() - 6.0
    }
}

/// A plausible CTC matrix: logits normalized to log-probabilities, with blanks
/// winning most frames and a dominant token every third frame.
fn synthetic_matrix(rng: &mut Rng, frames: usize, vocab: usize) -> Vec<f32> {
    let mut logits = vec![0f32; frames * vocab];
    for t in 0..frames {
        for v in 0..vocab {
            logits[t * vocab + v] = rng.normal() * 3.0;
        }
        if t % 3 == 1 {
            let winner = 2 + (rng.next() as usize % (vocab - 3));
            logits[t * vocab + winner] += 8.0;
        } else {
            logits[t * vocab] += 6.0; // blank often wins
        }
    }
    // Row-wise log-softmax.
    for t in 0..frames {
        let row = &mut logits[t * vocab..(t + 1) * vocab];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&x| (x - max).exp()).sum();
        let log_sum = max + sum.ln();
        for x in row.iter_mut() {
            *x -= log_sum;
        }
    }
    logits
}

fn matrix_input(ctc: &[f32], frames: usize, vocab: usize, phrases: &[Vec<i32>]) -> String {
    let mut s = format!("{frames} {vocab}\n");
    for chunk in ctc.chunks(8) {
        for v in chunk {
            s.push_str(&format!("{v:.9e} "));
        }
        s.push('\n');
    }
    for p in phrases {
        for (i, id) in p.iter().enumerate() {
            s.push_str(&format!("{}{}", if i == 0 { "" } else { " " }, id));
        }
        s.push('\n');
    }
    s
}

fn run_beamref(args: &[&str], input: &str) -> String {
    let mut child = Command::new(beamref().expect("clang++ compiled beamref"))
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn beamref");
    child
        .stdin
        .as_mut()
        .expect("beamref stdin")
        .write_all(input.as_bytes())
        .expect("write beamref stdin");
    let out = child.wait_with_output().expect("beamref output");
    assert!(out.status.success(), "beamref failed: {args:?}");
    String::from_utf8(out.stdout).expect("beamref output is utf8")
}

fn parse_ids(out: &str) -> Vec<i32> {
    out.split_whitespace().filter_map(|t| t.parse().ok()).collect()
}

fn check_case(name: &str, ctc: &[f32], frames: usize, vocab: usize) {
    let input = matrix_input(ctc, frames, vocab, &[]);

    let expected = run_beamref(&["greedy"], &input);
    let got = ctc::greedy_ids(ctc, frames, vocab);
    assert_eq!(parse_ids(&expected), got, "{name}: greedy ids differ");

    // Beam at the default width and at explicit widths on both sides of the
    // vocab<100 threshold.
    for width_arg in [None, Some("3"), Some("9")] {
        let mut args = vec!["beam"];
        if let Some(w) = width_arg {
            args.push(w);
        }
        let expected = run_beamref(&args, &input);
        let width = width_arg.map_or_else(|| ctc::default_width(vocab), |w| w.parse().unwrap());
        let search = Search::new(ctc, frames, vocab);
        let decode = ctc::beam_decode(&search, width);
        assert_eq!(
            parse_ids(&expected),
            decode.ids,
            "{name}: beam ids differ (width {width})"
        );
    }

    for width_arg in [None, Some("3"), Some("9")] {
        let mut args = vec!["hybrid"];
        if let Some(w) = width_arg {
            args.push(w);
        }
        let expected = run_beamref(&args, &input);
        let width = width_arg.map_or_else(|| ctc::default_width(vocab), |w| w.parse().unwrap());
        let search = Search::new(ctc, frames, vocab);
        let mut decoder = StubDecoder::new(vocab);
        let decode = hybrid::beam_decode(&search, width, &mut decoder).expect("hybrid decode");
        assert_eq!(
            parse_ids(&expected),
            decode.ids,
            "{name}: hybrid ids differ (width {width})"
        );
    }
}

#[test]
fn cpp_enumeration_matrices() {
    if beamref().is_none() {
        return;
    }
    // The matrices from Tests/BeamTests.cpp.
    let x = 0.5f32.ln();
    let mut ctc = vec![ctc::IMPOSSIBLE; 3 * 4];
    for i in 0..3 {
        ctc[4 * i] = x;
        ctc[4 * i + 2] = x;
    }
    check_case("blank+letter", &ctc, 3, 4);

    let mut clear = vec![ctc::IMPOSSIBLE; 3 * 5];
    clear[2] = 0.0;
    clear[5] = 0.0;
    clear[13] = 0.0;
    check_case("two-symbols", &clear, 3, 5);
}

#[test]
fn synthetic_matrices_parity() {
    if beamref().is_none() {
        return;
    }
    let mut rng = Rng(0xC0FFEE);
    for (frames, vocab) in [(12usize, 10usize), (25, 40), (15, 120), (40, 30)] {
        let ctc = synthetic_matrix(&mut rng, frames, vocab);
        check_case(&format!("random-{frames}x{vocab}"), &ctc, frames, vocab);
    }
}

#[test]
fn phrase_match_parity() {
    if beamref().is_none() {
        return;
    }
    let mut clear = vec![ctc::IMPOSSIBLE; 3 * 5];
    clear[2] = 0.0;
    clear[5] = 0.0;
    clear[13] = 0.0;
    let phrases = vec![vec![3, 2], vec![2, 3]];
    let input = matrix_input(&clear, 3, 5, &phrases);
    let expected = run_beamref(&["phrases"], &input);
    let search = Search::new(&clear, 3, 5);
    assert_eq!(expected.trim().parse::<i32>().unwrap(), search.r#match(&phrases));

    // Random matrices with random phrases, including an empty one.
    let mut rng = Rng(42);
    for (frames, vocab) in [(10usize, 12usize), (20, 30)] {
        let ctc = synthetic_matrix(&mut rng, frames, vocab);
        for trial in 0..3 {
            let mut phrases: Vec<Vec<i32>> = (0..4)
                .map(|_| {
                    (0..1 + rng.next() as usize % 4)
                        .map(|_| 2 + (rng.next() % (vocab as u64 - 3)) as i32)
                        .collect()
                })
                .collect();
            if trial == 0 {
                phrases.push(vec![]);
            }
            let input = matrix_input(&ctc, frames, vocab, &phrases);
            let expected = run_beamref(&["phrases"], &input);
            let got = Search::new(&ctc, frames, vocab).r#match(&phrases);
            assert_eq!(
                expected.trim().parse::<i32>().unwrap(),
                got,
                "phrase mismatch on {frames}x{vocab} trial {trial}: {phrases:?}"
            );
        }
    }
}

/// Optional smoke test against the real int8 ONNX artifact. Not run in CI:
/// it needs the ~203 MB model from `ops/onnx/` and is gated on env vars.
///
///   COMILLA_DECODE_MODEL=/path/encoder_ctc.int8.onnx \
///   COMILLA_DECODE_TOKENS=/path/tokens.json \
///   COMILLA_DECODE_INPUT=/path/crops.u8 \
///   cargo test -- --ignored real_model
#[test]
#[ignore]
fn real_model_smoke() {
    let (Ok(model), Ok(tokens), Ok(input)) = (
        std::env::var("COMILLA_DECODE_MODEL"),
        std::env::var("COMILLA_DECODE_TOKENS"),
        std::env::var("COMILLA_DECODE_INPUT"),
    ) else {
        eprintln!("set COMILLA_DECODE_MODEL, COMILLA_DECODE_TOKENS and COMILLA_DECODE_INPUT");
        return;
    };
    let raw = std::fs::read(&input).expect("reading crops");
    let frames = raw.len() / (88 * 88);
    assert!(frames > 0 && raw.len() % (88 * 88) == 0);
    let video: Vec<f32> = raw
        .iter()
        .map(|&px| (px as f32 / 255.0 - 0.421) / 0.165)
        .collect();
    let mut decoder = comilla_decode::session::Decoder::load(Path::new(&model), Path::new(&tokens))
        .expect("loading decoder");
    let log_probs = decoder.log_probs(&video, frames).expect("encoder run");
    assert_eq!(log_probs.len(), frames * decoder.tokens.len());
    let greedy = decoder.greedy_text(&log_probs, frames);
    let beam = decoder.beam_text(&log_probs, frames, 0);
    eprintln!("greedy: {greedy:?}\nbeam:   {beam:?}");
    assert!(decoder.tokens.len() > 4000);
}
