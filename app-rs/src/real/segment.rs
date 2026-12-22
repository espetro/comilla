//! Port of `Sources/Comilla/Recording.swift`: trim to lip movement, split at pauses, and pick
//! when a partial read is worth it. `crates/capture` already resamples to 25 fps.
//!
//! START and SUSTAIN compare the six-frame spread `sorted[4] - sorted[1]` of inner-lip
//! gap over outer mouth width. They were tuned on Apple Vision. On 8 GRID clips
//! (2026-12-22, `tools/offset-study/openness.py`) that spread matches MediaPipe
//! (speech median 0.0649 vs Vision 0.0629), so the same constants stay.

use std::collections::VecDeque;

use comilla_capture::MouthFrame;

/// Six-frame spread that starts an utterance. Vision-tuned; MediaPipe GRID speech p50 is 0.065.
const START: f32 = 0.043;
/// Six-frame spread that keeps an utterance going once it has started.
const SUSTAIN: f32 = 0.030;
const MAX_GAP: f64 = 0.32;

#[derive(Debug)]
pub struct Window {
    pub frames: Vec<MouthFrame>,
    pub is_final: bool,
}

#[derive(Default)]
pub struct Segmenter {
    matching_phrases: bool,
    ready: VecDeque<Window>,
    frames: Vec<MouthFrame>,
    previous: Option<f64>,
    /// Number of frames up to the latest movement; 0 before any.
    last_motion: usize,
    last_read: usize,
}

impl Segmenter {
    pub fn new(matching_phrases: bool) -> Self {
        Self {
            matching_phrases,
            ..Self::default()
        }
    }

    pub fn append(&mut self, frame: MouthFrame) {
        if self
            .previous
            .is_some_and(|t| frame.timestamp <= t || frame.timestamp - t >= MAX_GAP)
        {
            self.finish();
        }
        self.previous = Some(frame.timestamp);
        self.frames.push(frame);
        let count = self.frames.len();
        if count < 6 {
            return;
        }
        // Ignore one bad landmark. Smaller movements sustain speech once it has started.
        let mut gaps: Vec<f32> = self.frames[count - 6..]
            .iter()
            .map(|f| f.openness)
            .collect();
        gaps.sort_by(f32::total_cmp);
        let threshold = if self.last_motion == 0 {
            START
        } else {
            SUSTAIN
        };
        if gaps[4] - gaps[1] > threshold {
            self.last_motion = count;
        }
        let pause = if self.matching_phrases { 24 } else { 15 };
        if self.last_motion == 0 {
            // Keep a few frames from before the first movement.
            if count >= 10 {
                self.frames.remove(0);
            }
        } else if (self.matching_phrases && self.last_motion > 250)
            || count - self.last_motion >= pause
        {
            self.finish();
        } else if !self.matching_phrases && count >= 230 {
            // Split continuous speech near closed lips.
            let cut = (190..=205)
                .min_by(|&a, &b| self.frames[a].openness.total_cmp(&self.frames[b].openness))
                .unwrap_or(190);
            let head: Vec<MouthFrame> = self.frames.drain(..cut).collect();
            self.ready.push_back(Window {
                frames: head,
                is_final: true,
            });
            self.last_motion = self.last_motion.saturating_sub(cut);
            self.last_read = 0;
        }
    }

    pub fn end_utterance(&mut self) {
        self.finish();
        self.previous = None;
    }

    fn finish(&mut self) {
        if self.last_motion > 0 && self.frames.len() >= 10 {
            let mut frames = std::mem::take(&mut self.frames);
            frames.truncate(self.last_motion + 4);
            self.ready.push_back(Window {
                frames,
                is_final: true,
            });
        }
        self.frames.clear();
        self.last_motion = 0;
        self.last_read = 0;
    }

    /// The next finished utterance, or a partial one that has moved on enough.
    pub fn next_window(&mut self) -> Option<Window> {
        if let Some(window) = self.ready.pop_front() {
            return Some(window);
        }
        let count = self.frames.len();
        let fresh = !self.matching_phrases
            && (20..=190).contains(&count)
            && count / 10 > self.last_read / 10
            && self.last_motion > self.last_read + 3;
        fresh.then(|| {
            self.last_read = count;
            Window {
                frames: self.frames.clone(),
                is_final: false,
            }
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// `count` frames at 25 fps from frame `from`, with the lips moving or still.
    pub fn frames(from: usize, count: usize, moving: bool) -> Vec<MouthFrame> {
        (from..from + count)
            .map(|i| MouthFrame {
                gray: [0; 88 * 88],
                openness: if moving && i % 4 < 2 { 0.2 } else { 0.0 },
                timestamp: i as f64 * 0.04,
            })
            .collect()
    }

    fn finals(segmenter: &mut Segmenter) -> Vec<usize> {
        std::iter::from_fn(|| segmenter.next_window())
            .filter(|w| w.is_final)
            .map(|w| w.frames.len())
            .collect()
    }

    #[test]
    fn still_lips_make_no_window() {
        let mut segmenter = Segmenter::new(false);
        frames(0, 100, false)
            .into_iter()
            .for_each(|f| segmenter.append(f));
        segmenter.end_utterance();
        assert!(segmenter.next_window().is_none());
    }

    #[test]
    fn a_pause_ends_the_utterance() {
        let mut segmenter = Segmenter::new(false);
        let speech = frames(0, 40, true);
        let silence = frames(40, 30, false);
        speech
            .into_iter()
            .chain(silence)
            .for_each(|f| segmenter.append(f));
        let lengths = finals(&mut segmenter);
        assert_eq!(lengths.len(), 1);
        assert!((40..50).contains(&lengths[0]), "{lengths:?}");
    }

    #[test]
    fn long_speech_is_split_below_the_model_limit() {
        let mut segmenter = Segmenter::new(false);
        frames(0, 600, true)
            .into_iter()
            .for_each(|f| segmenter.append(f));
        segmenter.end_utterance();
        let lengths = finals(&mut segmenter);
        assert!(lengths.len() >= 3);
        assert!(lengths.iter().all(|&n| n <= 230), "{lengths:?}");
    }

    #[test]
    fn mediapipe_grid_clip_splits_speech_from_silence() {
        // GRID s1/bbaf2n, CC BY 4.0 (Cooke, Barker, Cunningham, Shao 2006).
        // 25 fps MediaPipe openness from capture-landmarks. Sheffield align:
        // sil until 0.95 s, speech through 2.12 s, sil to 2.98 s.
        let mut segmenter = Segmenter::new(false);
        for line in include_str!("fixtures/s1_bbaf2n.trace.csv")
            .lines()
            .skip(1)
        {
            let (time, openness) = line.split_once(',').expect(line);
            segmenter.append(MouthFrame {
                gray: [0; 88 * 88],
                openness: openness.parse().unwrap(),
                timestamp: time.parse().unwrap(),
            });
        }
        segmenter.end_utterance();
        let windows: Vec<_> = std::iter::from_fn(|| segmenter.next_window())
            .filter(|w| w.is_final)
            .collect();
        assert_eq!(windows.len(), 1, "{}", windows.len());
        let window = &windows[0];
        assert!(
            (40..65).contains(&window.frames.len()),
            "{}",
            window.frames.len()
        );
        let start = window.frames.first().unwrap().timestamp;
        let end = window.frames.last().unwrap().timestamp;
        assert!(start < 0.95, "{start}");
        assert!((2.12..2.8).contains(&end), "{end}");
    }
}
