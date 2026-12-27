//! 25 fps resampling, the same rule as `Recording.append` in `Sources/Comilla/Recording.swift`.

/// Seconds between output frames.
pub const STEP: f64 = 0.04;
/// Input frames further apart than this are not bridged.
const MAX_GAP: f64 = 0.32;

/// Picks the nearest input for every 40 ms slot.
pub struct Resampler<T> {
    previous: Option<(f64, T)>,
    next: f64,
}

impl<T> Default for Resampler<T> {
    fn default() -> Self {
        Self {
            previous: None,
            next: 0.0,
        }
    }
}

impl<T: Clone> Resampler<T> {
    /// Returns the `(slot time, frame)` pairs that `frame` completes.
    pub fn push(&mut self, time: f64, frame: T) -> Vec<(f64, T)> {
        let mut out = Vec::new();
        match &self.previous {
            Some((last, previous)) if time > *last && time - last < MAX_GAP => {
                while self.next <= time + 0.0001 {
                    let nearest = if self.next - last < time - self.next {
                        previous
                    } else {
                        &frame
                    };
                    out.push((self.next, nearest.clone()));
                    self.next += STEP;
                }
            }
            _ => {
                out.push((time, frame.clone()));
                self.next = time + STEP;
            }
        }
        self.previous = Some((time, frame));
        out
    }

    /// Forget the previous frame, for example when the face is lost.
    pub fn reset(&mut self) {
        self.previous = None;
    }
}
