//! Shared camera-format selection, kept platform-neutral so it is testable on macOS.
//! Used by the nokhwa-backed source on Windows and Linux.

/// The macOS camera asks for a 720p preset (`AVCaptureSessionPreset1280x720`,
/// falling back to `High`). This picks the closest decodable format to that.
pub const TARGET_WIDTH: u32 = 1280;
pub const TARGET_HEIGHT: u32 = 720;

/// One candidate camera format as `(width, height, fps)`.
pub type FormatCandidate = (u32, u32, u32);

/// Index of the best candidate, or `None` when the list is empty.
///
/// Picks the format closest to the 1280x720 target by squared pixel distance,
/// whether it fits inside or overshoots it; higher frame rates win ties.
pub fn choose_format(candidates: &[FormatCandidate]) -> Option<usize> {
    let key = |&(w, h, _fps): &FormatCandidate| {
        let dx = w as i64 - TARGET_WIDTH as i64;
        let dy = h as i64 - TARGET_HEIGHT as i64;
        (dx * dx + dy * dy) as u64
    };
    candidates
        .iter()
        .enumerate()
        .min_by(|(ia, a), (ib, b)| (key(a), b.2).cmp(&(key(b), a.2)).then(ia.cmp(ib)))
        .map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_largest_frame_inside_720p() {
        let c = [(640, 480, 30), (1280, 720, 30), (1920, 1080, 30)];
        assert_eq!(choose_format(&c), Some(1));
    }

    #[test]
    fn falls_back_to_smallest_overshoot() {
        let c = [(320, 240, 30), (1920, 1080, 30), (1280, 960, 30)];
        // 1280x960 is closer to 720p than 1920x1080 or 320x240.
        assert_eq!(choose_format(&c), Some(2));
    }

    #[test]
    fn frame_rate_breaks_resolution_ties() {
        let c = [(1280, 720, 15), (1280, 720, 30)];
        assert_eq!(choose_format(&c), Some(1));
    }

    #[test]
    fn empty_list_has_no_choice() {
        assert_eq!(choose_format(&[]), None);
    }
}
