//! Shared camera-format selection, kept platform-neutral so it is testable on macOS.
//! Used by the nokhwa-backed source on Windows and Linux.

use std::cmp::Reverse;

/// The macOS camera asks for a 720p preset (`AVCaptureSessionPreset1280x720`,
/// falling back to `High`). This picks the closest decodable format to that.
pub const TARGET_WIDTH: u32 = 1280;
pub const TARGET_HEIGHT: u32 = 720;

/// One candidate camera format.
#[derive(Clone, Copy, Debug)]
pub struct FormatCandidate {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// `true` when the payload is compressed MJPEG and needs a JPEG decode
    /// per frame; `false` for uncompressed formats.
    pub mjpeg: bool,
}

/// Index of the best candidate, or `None` when the list is empty.
///
/// Picks the format closest to the 1280x720 target by squared pixel distance,
/// whether it fits inside or overshoots it. Higher frame rates win next, then
/// uncompressed formats over MJPEG at equal resolution and rate: decoding is
/// cheap but lossy, so raw wins only once resolution and fps already tie.
pub fn choose_format(candidates: &[FormatCandidate]) -> Option<usize> {
    candidates
        .iter()
        .enumerate()
        .min_by_key(|(_, c)| {
            let dx = c.width as i64 - TARGET_WIDTH as i64;
            let dy = c.height as i64 - TARGET_HEIGHT as i64;
            ((dx * dx + dy * dy) as u64, Reverse(c.fps), c.mjpeg)
        })
        .map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(w: u32, h: u32, fps: u32) -> FormatCandidate {
        FormatCandidate { width: w, height: h, fps, mjpeg: false }
    }

    fn mjpeg(w: u32, h: u32, fps: u32) -> FormatCandidate {
        FormatCandidate { width: w, height: h, fps, mjpeg: true }
    }

    #[test]
    fn prefers_largest_frame_inside_720p() {
        let c = [raw(640, 480, 30), raw(1280, 720, 30), raw(1920, 1080, 30)];
        assert_eq!(choose_format(&c), Some(1));
    }

    #[test]
    fn falls_back_to_smallest_overshoot() {
        let c = [raw(320, 240, 30), raw(1920, 1080, 30), raw(1280, 960, 30)];
        // 1280x960 is closer to 720p than 1920x1080 or 320x240.
        assert_eq!(choose_format(&c), Some(2));
    }

    #[test]
    fn frame_rate_breaks_resolution_ties() {
        let c = [raw(1280, 720, 15), raw(1280, 720, 30)];
        assert_eq!(choose_format(&c), Some(1));
    }

    #[test]
    fn closer_mjpeg_beats_far_raw() {
        // A 720p MJPEG camera is better than a 480p raw one: resolution first.
        let c = [raw(640, 480, 30), mjpeg(1280, 720, 30)];
        assert_eq!(choose_format(&c), Some(1));
    }

    #[test]
    fn raw_wins_only_after_resolution_and_fps() {
        // Same resolution, MJPEG at higher fps still wins on frame rate.
        let c = [raw(1280, 720, 15), mjpeg(1280, 720, 30)];
        assert_eq!(choose_format(&c), Some(1));
        // Identical resolution and fps: the uncompressed format wins.
        let c = [mjpeg(1280, 720, 30), raw(1280, 720, 30)];
        assert_eq!(choose_format(&c), Some(1));
    }

    #[test]
    fn empty_list_has_no_choice() {
        assert_eq!(choose_format(&[]), None);
    }
}
