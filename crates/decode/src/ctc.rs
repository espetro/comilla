//! CTC decode, ported from `Engine/Beam.h` and the decode loop in `Engine/main.cpp`.
//!
//! The C++ engine is a hybrid: an autoregressive decoder scores each expansion
//! (`model.step`) and the CTC matrix only scores the alignment of the token
//! sequence (`Search::paths`, weight 0.1). The ONNX export carries the encoder
//! and the CTC head only — the attention decoder and the language model stay
//! server-side (roadmap M1.1) — so this module decodes from the CTC log-probs
//! alone. Everything that is a pure function of the CTC matrix keeps the C++
//! semantics exactly: `log_add`, the blank/symbol path split, `finish`,
//! `boost`, `match` and the text rule in `Engine/main.cpp`.
//!
//! What changes is the search driver. `Engine/main.cpp` extends every beam once
//! per decoder step; with no decoder there is no per-step distribution, so
//! [`beam_decode`] walks the frames instead: at each frame every live
//! hypothesis may stay (emit blank) or take one of the frame's top tokens.
//! Hypotheses are ranked by the same quantity `Beam.h` tracks — the CTC
//! forward probability of the token sequence — restricted to the frames
//! consumed so far (`paths[t + 1].total()`), which keeps partial scores
//! comparable across hypotheses of different lengths.
//!
//! The personalization bonus is accepted and applied the way `Beam.h` intends
//! (it can nudge the ranking but is capped per token), folded into the ranking
//! at a fixed 0.1 weight so it stays subordinate to the CTC evidence.

/// `lip::impossible`: log-probability floor used by `Engine/Beam.h`.
pub const IMPOSSIBLE: f32 = -1e20;

/// `lip::Search::maxBonus`: the largest bonus any token may add to its score.
pub const MAX_BONUS: f32 = 1.0;

/// `lip::logAdd`, same cutoff so results match the C++ bit for bit.
#[inline]
pub fn log_add(a: f32, b: f32) -> f32 {
    let diff = (a - b).abs();
    a.max(b) + if diff > 18.0 { 0.0 } else { (-diff).exp().ln_1p() }
}

/// `lip::Paths`: the two CTC end states of one alignment prefix.
#[derive(Clone, Copy, Debug)]
pub struct Paths {
    /// Alignments of the prefix ending in a blank.
    pub blank: f32,
    /// Alignments of the prefix ending in its last symbol.
    pub symbol: f32,
}

impl Default for Paths {
    fn default() -> Self {
        Self {
            blank: IMPOSSIBLE,
            symbol: IMPOSSIBLE,
        }
    }
}

impl Paths {
    #[inline]
    pub fn total(&self) -> f32 {
        log_add(self.blank, self.symbol)
    }
}

/// `lip::Beam`: one hypothesis — a token sequence plus its CTC path table.
/// `paths` always has `frames + 1` entries, the full forward table over every
/// frame, exactly as `Search::extend` computes it.
#[derive(Clone, Debug)]
pub struct Beam {
    /// Token ids; element 0 is the end-of-sentence sentinel the C++ decoder
    /// seeds every beam with.
    pub tokens: Vec<i32>,
    pub paths: Vec<Paths>,
    /// Accumulated decoder-side score. With no autoregressive decoder this
    /// only carries personalization bonuses.
    pub decoder: f32,
    /// `0.9 * decoder + 0.1 * prefix`, as in `Beam.h`.
    pub score: f32,
    /// Index of the beam this one was extended from.
    pub parent: usize,
}

/// `lip::Search`: CTC scoring state over a `[frames, size]` log-probability
/// matrix, row-major, exactly the layout `Engine/Beam.h` expects.
pub struct Search<'a> {
    /// `frames * size` log-probabilities; row `t` is frame `t`.
    pub ctc: &'a [f32],
    pub frames: usize,
    /// Vocabulary size including blank (0), unknown (1) and end (`size - 1`).
    pub size: usize,
    /// Personalization bonus per token in permille (0..=1000). Empty means the
    /// stock decoder, exactly like the C++ `bonus` vector.
    pub bonus: Vec<i32>,
}

impl<'a> Search<'a> {
    pub fn new(ctc: &'a [f32], frames: usize, size: usize) -> Self {
        Self {
            ctc,
            frames,
            size,
            bonus: Vec::new(),
        }
    }

    /// `Search::start`: the empty hypothesis, seeded with the end token and a
    /// blank-only path table.
    pub fn start(&self) -> Beam {
        let mut beam = Beam {
            tokens: vec![self.size as i32 - 1],
            paths: vec![Paths::default(); self.frames + 1],
            decoder: 0.0,
            score: IMPOSSIBLE,
            parent: 0,
        };
        beam.paths[0].blank = 0.0;
        for t in 0..self.frames {
            beam.paths[t + 1].blank = beam.paths[t].blank + self.ctc[t * self.size];
        }
        beam
    }

    /// `Search::extend`: append `id` to `beam.tokens` and rebuild the child's
    /// CTC path table. `score` is the decoder-side log-probability of emitting
    /// `id`; pass `boost(id)` via [`Self::extend_personalized`] or 0.0.
    pub fn extend(&self, beam: &Beam, row: usize, id: i32, score: f32) -> Beam {
        let mut next = Beam {
            tokens: beam.tokens.clone(),
            paths: vec![Paths::default(); self.frames + 1],
            decoder: beam.decoder + score,
            score: IMPOSSIBLE,
            parent: row,
        };
        next.tokens.push(id);
        let repeats = id == *beam.tokens.last().unwrap();
        let mut prefix = IMPOSSIBLE;
        for t in 0..self.frames {
            let probs = &self.ctc[t * self.size..(t + 1) * self.size];
            let first = if repeats {
                beam.paths[t].blank
            } else {
                beam.paths[t].total()
            };
            next.paths[t + 1] = Paths {
                blank: next.paths[t].total() + probs[0],
                symbol: log_add(first, next.paths[t].symbol) + probs[id as usize],
            };
            prefix = log_add(prefix, first + probs[id as usize]);
        }
        next.score = 0.9 * next.decoder + 0.1 * prefix;
        next
    }

    /// The bonus one token adds to its own score, capped at [`MAX_BONUS`].
    pub fn boost(&self, id: i32) -> f32 {
        if self.bonus.is_empty() || id < 0 || id as usize >= self.bonus.len() {
            return 0.0;
        }
        MAX_BONUS * self.bonus[id as usize].clamp(0, 1000) as f32 / 1000.0
    }

    /// `Search::extendPersonalized`: `extend` with the token's bonus folded
    /// into the decoder score.
    pub fn extend_personalized(&self, beam: &Beam, row: usize, id: i32, score: f32) -> Beam {
        self.extend(beam, row, id, score + self.boost(id))
    }

    /// `Search::finish`: score a hypothesis that ends now, against a complete
    /// alignment rather than an open prefix.
    pub fn finish(&self, beam: &Beam, eos: f32) -> f32 {
        0.9 * (beam.decoder + eos) + 0.1 * beam.paths[self.frames].total()
    }

    /// `Search::match`: score complete alignments against every phrase and
    /// return the winner, or -1 when nothing matches well enough. Ported
    /// exactly, including the per-token length normalization and the two
    /// thresholds scaled by `ln(vocab)`.
    pub fn r#match(&self, phrases: &[Vec<i32>]) -> i32 {
        let mut peak = 0.0f32;
        for t in 0..self.frames {
            let row = &self.ctc[t * self.size..(t + 1) * self.size];
            peak += row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        }
        let mut best = f32::INFINITY;
        let mut second = f32::INFINITY;
        let mut winner = -1i32;
        for (i, ids) in phrases.iter().enumerate() {
            if ids.is_empty() || ids.len() > self.frames {
                continue;
            }
            let mut beam = self.start();
            for &id in ids {
                beam = self.extend(&beam, 0, id, 0.0);
            }
            let cost = (peak - beam.paths[self.frames].total()) / ids.len() as f32;
            if cost < best {
                second = best;
                best = cost;
                winner = i as i32;
            } else {
                second = second.min(cost);
            }
        }
        // Reject weak and near-tied matches. Scale both thresholds for the
        // different vocabularies (English subwords and Spanish letters), as in
        // the C++ comment.
        let scale = (self.size as f32).ln();
        if best < 0.55 * scale && second - best > 0.06 * scale {
            winner
        } else {
            -1
        }
    }
}

/// The CTC log-probability of a hypothesis restricted to the first `frames`
/// consumed frames — `paths[frames].total()` in `Beam.h` terms. This is the
/// ranking score of [`beam_decode`]: every live hypothesis has consumed the
/// same number of frames, so partial scores stay comparable.
#[inline]
pub fn path_score(beam: &Beam, frames: usize) -> f32 {
    beam.paths[frames].total()
}

/// Beam width rule from `Engine/main.cpp`: small vocabularies (the Spanish
/// letter table) get a wider beam than the 5049-piece English table.
pub fn default_width(vocab: usize) -> usize {
    if vocab < 100 {
        12
    } else {
        6
    }
}

/// Candidate token ids for one expansion, in the order `Engine/main.cpp`
/// builds them: every id from 2 to `size - 2`, i.e. excluding blank, unknown
/// and end. Selection inside a frame takes the top `count` by log-probability.
pub fn candidate_ids(size: usize) -> impl Iterator<Item = i32> {
    2..size as i32 - 1
}

/// Per-frame argmax of a CTC log-probability matrix. Used by the M1.4
/// parity sidecar: agreement is computed on these ids, not on collapsed text.
pub fn argmax_ids(ctc: &[f32], frames: usize, size: usize) -> Vec<i32> {
    (0..frames)
        .map(|t| {
            let row = &ctc[t * size..(t + 1) * size];
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = i;
                }
            }
            best as i32
        })
        .collect()
}

/// Greedy CTC decode, the same rule as `ops/onnx/regress.py::decode`: best
/// token per frame, consecutive repeats collapsed, blank (0) and end
/// (`size - 1`) dropped. Returns the surviving token ids.
pub fn greedy_ids(ctc: &[f32], frames: usize, size: usize) -> Vec<i32> {
    let mut ids = Vec::new();
    let mut previous = -1i32;
    for id in argmax_ids(ctc, frames, size) {
        if id != previous && id > 0 && id < size as i32 - 1 {
            ids.push(id);
        }
        previous = id;
    }
    ids
}

/// What [`beam_decode`] returns: the best token sequence and its final CTC
/// score (`paths[frames].total()`).
pub struct BeamDecode {
    /// Token ids without the leading end-of-sentence sentinel. Repeats are
    /// kept verbatim, like the app: the beam's scoring already accounts for
    /// CTC collapse, and `Engine/main.cpp` renders every non-eos id.
    pub ids: Vec<i32>,
    /// Final CTC forward log-probability of the sequence over all frames.
    pub score: f32,
}

/// CTC beam search over the log-probability matrix, ported from the decode
/// loop in `Engine/main.cpp` with the frame as the step.
///
/// At each frame every live hypothesis may emit blank (it stays) or one of
/// the frame's top `width + 2` candidate tokens, capped at the candidate
/// count `Engine/main.cpp` uses. Hypotheses are ranked by
/// [`path_score`] at the current frame and pruned to `width`.
///
/// `bonus`, when non-empty, is a per-token personalization weight in permille
/// applied exactly like `Beam.h`: it orders the candidate shortlist and adds
/// `boost(id)` to the hypothesis's decoder score, which enters the ranking at
/// a fixed 0.1 weight so a preference can nudge but never outvote the model.
pub fn beam_decode(search: &Search, width: usize) -> BeamDecode {
    let frames = search.frames;
    let size = search.size;
    if frames == 0 {
        return BeamDecode {
            ids: Vec::new(),
            score: IMPOSSIBLE,
        };
    }
    let candidates: Vec<i32> = candidate_ids(size).collect();
    let take = (width + 2).min(candidates.len());

    let mut hyps = vec![search.start()];
    let mut seen: std::collections::HashSet<Vec<i32>> =
        std::collections::HashSet::from([vec![size as i32 - 1]]);

    for t in 0..frames {
        let row = &search.ctc[t * size..(t + 1) * size];
        // Top `take` candidates for this frame, by log-probability plus any
        // personalization boost — the same ordering `Engine/main.cpp` applies.
        let mut top: Vec<i32> = candidates.clone();
        top.sort_by(|&a, &b| {
            (row[b as usize] + search.boost(b))
                .total_cmp(&(row[a as usize] + search.boost(a)))
                .then_with(|| a.cmp(&b))
        });
        top.truncate(take);

        let mut next = Vec::with_capacity(hyps.len() * (take + 1));
        for (row_index, hyp) in hyps.iter().enumerate() {
            // Staying is the blank emission: the hypothesis carries over with
            // its path table already computed for every frame.
            next.push(hyp.clone());
            for &id in &top {
                let child = if search.bonus.is_empty() {
                    search.extend(hyp, row_index, id, 0.0)
                } else {
                    search.extend_personalized(hyp, row_index, id, 0.0)
                };
                if seen.insert(child.tokens.clone()) {
                    next.push(child);
                }
            }
        }
        // Ranking: the CTC forward over the frames consumed so far, plus the
        // accumulated personalization bonus at the same 0.1 weight Beam.h
        // gives its non-decoder term.
        let bonus_weight = 0.1f32;
        next.sort_by(|a, b| {
            let sa = path_score(a, t + 1) + bonus_weight * a.decoder;
            let sb = path_score(b, t + 1) + bonus_weight * b.decoder;
            sb.total_cmp(&sa).then_with(|| a.tokens.cmp(&b.tokens))
        });
        next.truncate(width);
        hyps = next;
    }

    let best = hyps
        .into_iter()
        .max_by(|a, b| {
            (path_score(a, frames) + 0.1 * a.decoder).total_cmp(&(path_score(b, frames) + 0.1 * b.decoder))
        })
        .unwrap_or_else(|| search.start());
    BeamDecode {
        ids: best.tokens[1..].to_vec(),
        score: path_score(&best, frames),
    }
}

/// Render token ids as text with the rule `Engine/main.cpp` uses: the end
/// token is skipped, `<space>` becomes a space and a leading `▁` becomes a
/// space plus the rest. Anything else is appended verbatim.
pub fn render(tokens: &[String], ids: &[i32], eos: i32) -> String {
    let mut text = String::new();
    for &id in ids {
        if id == eos {
            continue;
        }
        let token = tokens.get(id as usize).map(String::as_str).unwrap_or("");
        if token == "<space>" {
            text.push(' ');
        } else if let Some(rest) = token.strip_prefix('▁') {
            text.push(' ');
            text.push_str(rest);
        } else {
            text.push_str(token);
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    // Ports of the assertions in Tests/BeamTests.cpp, so the scoring semantics
    // are checked against the same numbers the C++ harness checks.

    #[test]
    fn paths_match_cpp_enumeration() {
        let x = 0.5f32.ln();
        let mut ctc = vec![IMPOSSIBLE; 3 * 4];
        for i in 0..3 {
            ctc[4 * i] = x;
            ctc[4 * i + 2] = x;
        }
        let search = Search::new(&ctc, 3, 4);
        let empty = search.start();
        let a = search.extend(&empty, 0, 2, 0.0);
        let aa = search.extend(&a, 0, 2, 0.0);
        let check = |score: f32, probability: f32| {
            assert!(
                (score.exp() - probability).abs() < 1e-4,
                "{score} vs {probability}"
            );
        };
        check(a.score / 0.1, 7.0 / 8.0);
        check(search.finish(&empty, 0.0) / 0.1, 1.0 / 8.0);
        check(search.finish(&a, 0.0) / 0.1, 6.0 / 8.0);
        check(search.finish(&aa, 0.0) / 0.1, 1.0 / 8.0);
        // A third repeat has no valid alignment: probability ~0.
        check(search.extend(&aa, 0, 2, 0.0).score / 0.1, 0.0);
    }

    #[test]
    fn phrase_match_matches_cpp() {
        let mut clear = vec![IMPOSSIBLE; 3 * 5];
        clear[2] = 0.0;
        clear[5] = 0.0;
        clear[13] = 0.0;
        let phrase = Search::new(&clear, 3, 5);
        assert_eq!(phrase.r#match(&[vec![3, 2], vec![2, 3]]), 1);
        assert_eq!(phrase.r#match(&[vec![3, 2], vec![3, 3]]), -1);
        assert_eq!(phrase.r#match(&[vec![2, 3, 2, 3], vec![]]), -1);
        let mut clear2 = clear.clone();
        clear2[12] = -0.01;
        let phrase2 = Search::new(&clear2, 3, 5);
        assert_eq!(phrase2.r#match(&[vec![2, 2], vec![2, 3]]), -1);
    }

    #[test]
    fn personalization_bonus_matches_cpp() {
        let mut clear = vec![IMPOSSIBLE; 3 * 5];
        clear[2] = 0.0;
        clear[5] = 0.0;
        clear[13] = 0.0;
        let mut bonus = vec![0i32; 5];
        bonus[2] = 500;
        let mut personalized = Search::new(&clear, 3, 5);
        personalized.bonus = bonus.clone();
        assert_eq!(personalized.boost(2), 0.5);
        assert_eq!(personalized.boost(3), 0.0);
        personalized.bonus[3] = 5000;
        assert_eq!(personalized.boost(3), 1.0);
        personalized.bonus[3] = -1;
        assert_eq!(personalized.boost(3), 0.0);
        personalized.bonus[3] = 0;

        let plain = Search::new(&clear, 3, 5);
        let plain_beam = plain.extend(&plain.start(), 0, 2, 0.0);
        let lifted = personalized.extend_personalized(&personalized.start(), 0, 2, 0.0);
        assert!(lifted.score > plain_beam.score);
        assert!((lifted.score - plain_beam.score - 0.9 * personalized.boost(2)).abs() < 1e-6);
        let untouched = personalized.extend_personalized(&personalized.start(), 0, 3, 0.0);
        let before = plain.extend(&plain.start(), 0, 3, 0.0);
        assert_eq!(untouched.score, before.score);
        assert_eq!(
            personalized.r#match(&[vec![3, 2], vec![2, 3]]),
            plain.r#match(&[vec![3, 2], vec![2, 3]])
        );
        let stock = Search::new(&clear, 3, 5);
        assert_eq!(stock.boost(2), 0.0);
        assert_eq!(
            stock.extend_personalized(&stock.start(), 0, 2, 0.0).score,
            plain_beam.score
        );
        let _ = bonus;
    }

    #[test]
    fn greedy_collapses_repeats_and_drops_blank() {
        // argmax sequence: blank, a, a, blank, b, eos → "ab" ids [2, 3]-style
        let size = 6;
        let mut ctc = vec![IMPOSSIBLE; 6 * size];
        let mut put = |t: usize, id: usize| ctc[t * size + id] = 0.0;
        put(0, 0);
        put(1, 2);
        put(2, 2);
        put(3, 0);
        put(4, 3);
        put(5, size - 1);
        assert_eq!(greedy_ids(&ctc, 6, size), vec![2, 3]);
    }

    #[test]
    fn render_follows_engine_text_rule() {
        let tokens: Vec<String> = ["<blank>", "<unk>", "a", "<space>", "▁bc", "<eos>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(render(&tokens, &[3, 2, 4, 3, 5], 5), " a bc ");
    }
}
