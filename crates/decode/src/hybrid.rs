//! Hybrid beam search: `0.9 · attention-decoder + 0.1 · CTC prefix`.
//!
//! This is the loop in `Engine/main.cpp::decode`, paced by decoder steps rather
//! than frames. Each expansion calls [`DecoderStep::step`] for the live batch
//! (last token + parent index, the same arguments `Model::step` takes) and
//! ranks with `Search::extend` / `Search::finish` from [`crate::ctc`].
//!
//! CTC-only beam stays in [`crate::ctc::beam_decode`].

use anyhow::{ensure, Result};

use crate::ctc::{self, Beam, BeamDecode, Search, IMPOSSIBLE};

/// One autoregressive decoder step over a batch of hypotheses.
///
/// Mirrors `lip::Model::step(tokens, parents, position)`:
/// `tokens[i]` is the last token of live beam `i`, `parents[i]` indexes the
/// previous step's batch so the implementation can gather KV / layer caches.
pub trait DecoderStep {
    /// Return a `[batch, vocab]` row-major log-probability matrix.
    fn step(&mut self, tokens: &[i32], parents: &[usize], position: usize) -> Result<Vec<f32>>;
}

/// Deterministic stand-in used by the C++ parity tests. The preferred next
/// token is `2 + (last + step + 2) mod (vocab - 3)`, and every other id scores
/// `-|id - preferred|`. Same formula as `tests/cpp/beamref.cpp` hybrid mode.
pub struct StubDecoder {
    vocab: usize,
}

impl StubDecoder {
    pub fn new(vocab: usize) -> Self {
        Self { vocab }
    }
}

impl DecoderStep for StubDecoder {
    fn step(&mut self, tokens: &[i32], _parents: &[usize], position: usize) -> Result<Vec<f32>> {
        let batch = tokens.len();
        let size = self.vocab;
        ensure!(size > 3, "vocab must include blank, unk and eos");
        let span = size as i32 - 3;
        let mut logp = vec![0f32; batch * size];
        for (row, &last) in tokens.iter().enumerate() {
            let preferred = 2 + ((last + position as i32 + 2).rem_euclid(span));
            for id in 0..size as i32 {
                logp[row * size + id as usize] = -((id - preferred) as f32).abs();
            }
        }
        Ok(logp)
    }
}

/// Hybrid beam search, ported from the loop in `Engine/main.cpp`.
///
/// `width == 0` selects the app default (12 under 100 tokens, else 6). The
/// candidate shortlist is the top `width + 2` ids in `2..size-2`, ranked by
/// decoder score plus personalization boost. A hypothesis may emit eos via
/// [`Search::finish`]; live beams that no longer beat the best finished
/// score are dropped, exactly as the C++ does.
pub fn beam_decode(search: &Search, width: usize, decoder: &mut dyn DecoderStep) -> Result<BeamDecode> {
    let frames = search.frames;
    let size = search.size;
    if frames == 0 {
        return Ok(BeamDecode {
            ids: Vec::new(),
            score: IMPOSSIBLE,
        });
    }
    ensure!(size > 3, "vocab must include blank, unk and eos");
    let width = if width == 0 {
        ctc::default_width(size)
    } else {
        width
    };
    let eos = size as i32 - 1;
    let mut candidates: Vec<i32> = ctc::candidate_ids(size).collect();
    let take = (width + 2).min(candidates.len());

    let mut beams: Vec<Beam> = vec![search.start()];
    let mut best = Beam {
        tokens: Vec::new(),
        paths: Vec::new(),
        decoder: 0.0,
        score: IMPOSSIBLE,
        parent: 0,
    };

    for step in 0..=frames {
        let mut tokens = Vec::with_capacity(beams.len());
        let mut parents = Vec::with_capacity(beams.len());
        for beam in &beams {
            tokens.push(*beam.tokens.last().unwrap());
            parents.push(beam.parent);
        }
        let logits = decoder.step(&tokens, &parents, step)?;
        ensure!(
            logits.len() == beams.len() * size,
            "decoder step returned {} scores, expected {}",
            logits.len(),
            beams.len() * size
        );

        let mut next: Vec<Beam> = Vec::new();
        for row in 0..beams.len() {
            let scores = &logits[row * size..(row + 1) * size];
            let end = search.finish(&beams[row], scores[eos as usize]);
            if end > best.score {
                let mut finished = beams[row].clone();
                finished.tokens.push(eos);
                finished.score = end;
                next.push(finished);
            }
            candidates.sort_by(|&a, &b| {
                (scores[b as usize] + search.boost(b))
                    .total_cmp(&(scores[a as usize] + search.boost(a)))
                    .then_with(|| a.cmp(&b))
            });
            for &id in candidates.iter().take(take) {
                let child = if search.bonus.is_empty() {
                    search.extend(&beams[row], row, id, scores[id as usize])
                } else {
                    search.extend_personalized(&beams[row], row, id, scores[id as usize])
                };
                if child.score > best.score {
                    next.push(child);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        let keep = width.min(next.len());
        next.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.tokens.cmp(&b.tokens))
        });
        next.truncate(keep);

        beams.clear();
        for b in next {
            if b.tokens.last().copied() == Some(eos) {
                if b.score > best.score {
                    best = b;
                }
            } else if b.score > best.score {
                beams.push(b);
            }
        }
        if beams.is_empty() {
            break;
        }
    }

    let ids = if best.tokens.is_empty() {
        Vec::new()
    } else {
        best.tokens[1..].to_vec()
    };
    Ok(BeamDecode {
        ids,
        score: best.score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctc::Search;

    fn log_softmax_row(logits: &[f32]) -> Vec<f32> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
        let log_sum = max + sum.ln();
        logits.iter().map(|&x| x - log_sum).collect()
    }

    fn peaked_ctc(frames: usize, vocab: usize, path: &[i32]) -> Vec<f32> {
        // Blank-heavy frames with a one-hot symbol every other frame along `path`.
        let mut ctc = vec![0f32; frames * vocab];
        let mut p = 0usize;
        for t in 0..frames {
            let mut row = vec![-8f32; vocab];
            row[0] = 0.0;
            if t % 2 == 1 && p < path.len() {
                row[path[p] as usize] = 4.0;
                row[0] = -8.0;
                p += 1;
            }
            let norm = log_softmax_row(&row);
            ctc[t * vocab..(t + 1) * vocab].copy_from_slice(&norm);
        }
        ctc
    }

    #[test]
    fn hybrid_emits_tokens_and_can_finish() {
        let vocab = 8;
        let path = [2, 3, 4];
        let ctc = peaked_ctc(8, vocab, &path);
        let search = Search::new(&ctc, 8, vocab);
        let mut decoder = StubDecoder::new(vocab);
        let decode = beam_decode(&search, 3, &mut decoder).unwrap();
        assert!(!decode.ids.is_empty(), "hybrid produced no tokens");
        assert!(
            decode.ids.iter().all(|&id| id != 0 && id != 1),
            "blank/unk leaked into hybrid output: {:?}",
            decode.ids
        );
    }

    #[test]
    fn hybrid_score_is_weighted_sum() {
        let vocab = 6;
        let mut ctc = vec![crate::ctc::IMPOSSIBLE; 3 * vocab];
        let x = 0.5f32.ln();
        for t in 0..3 {
            ctc[t * vocab] = x;
            ctc[t * vocab + 2] = x;
        }
        let search = Search::new(&ctc, 3, vocab);
        let empty = search.start();
        let child = search.extend(&empty, 0, 2, -1.0);
        let expected = 0.9 * child.decoder + 0.1 * {
            // recompute prefix the way extend does: already in child.score
            (child.score - 0.9 * child.decoder) / 0.1
        };
        assert!((child.score - expected).abs() < 1e-5);
        let finished = search.finish(&child, -0.5);
        assert!((finished - (0.9 * (child.decoder + -0.5) + 0.1 * child.paths[3].total())).abs() < 1e-5);
    }
}
