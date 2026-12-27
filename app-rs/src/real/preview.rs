//! The preview is the mouth crop the model reads, as in the Swift app, not the camera picture.

use std::sync::{Arc, Mutex, PoisonError};

use comilla_capture::{FaceState, SIDE, Update};

use crate::backends::PreviewFrame;

/// Seconds the last picture stays up after the face is gone.
const HOLD: f64 = 0.32;

/// The newest picture nobody has read yet.
pub type PreviewSlot = Arc<Mutex<Option<PreviewFrame>>>;

/// Follows one stream on the capture thread.
#[derive(Default)]
pub struct Preview {
    slot: PreviewSlot,
    /// Timestamp of the last update with a face.
    last_face: Option<f64>,
}

impl Preview {
    pub fn new(slot: PreviewSlot) -> Self {
        Self {
            slot,
            last_face: None,
        }
    }

    /// Publishes the update's newest crop. Returns false, and takes the picture back, once no
    /// face has been seen for longer than [`HOLD`].
    pub fn observe(&mut self, update: &Update) -> bool {
        if update.state == FaceState::Detected {
            self.last_face = Some(update.timestamp);
        }
        let held = self
            .last_face
            .is_some_and(|seen| update.timestamp - seen <= HOLD);
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if !held {
            *slot = None;
        } else if let Some(gray) = update
            .crop
            .as_ref()
            .or_else(|| update.frames.last().map(|frame| &frame.gray))
        {
            *slot = Some(mirrored(gray));
        }
        held
    }
}

/// Mirrored, as people expect to see themselves. The model keeps the unmirrored crop.
fn mirrored(gray: &[u8; SIDE * SIDE]) -> PreviewFrame {
    let bgra = gray
        .chunks(SIDE)
        .flat_map(|row| row.iter().rev())
        .flat_map(|&v| [v, v, v, 255])
        .collect();
    PreviewFrame {
        width: SIDE as u32,
        height: SIDE as u32,
        bgra,
    }
}

#[cfg(test)]
mod tests {
    use comilla_capture::MouthFrame;

    use super::*;

    /// Black, with one white pixel at the left of the first row.
    fn crop(shade: u8) -> MouthFrame {
        let mut gray = [shade; SIDE * SIDE];
        gray[0] = 255;
        MouthFrame {
            gray,
            openness: 0.0,
            timestamp: 0.0,
        }
    }

    fn update(timestamp: f64, state: FaceState, frames: Vec<MouthFrame>) -> Update {
        let crop = frames.last().map(|frame| frame.gray);
        Update {
            timestamp,
            state,
            frames,
            crop,
            anchors: None,
        }
    }

    fn taken(slot: &PreviewSlot) -> Option<PreviewFrame> {
        slot.lock().unwrap().take()
    }

    #[test]
    fn the_picture_is_the_newest_crop_mirrored_in_gray() {
        let slot = PreviewSlot::default();
        let mut preview = Preview::new(slot.clone());
        assert!(preview.observe(&update(1.0, FaceState::Detected, vec![crop(1), crop(7)])));

        let picture = taken(&slot).unwrap();
        assert_eq!((picture.width, picture.height), (88, 88));
        assert_eq!(picture.bgra.len(), 88 * 88 * 4);
        assert_eq!(picture.bgra[..4], [7, 7, 7, 255]);
        assert_eq!(picture.bgra[87 * 4..88 * 4], [255, 255, 255, 255]);
    }

    #[test]
    fn there_is_no_picture_without_a_face() {
        let slot = PreviewSlot::default();
        let mut preview = Preview::new(slot.clone());
        assert!(!preview.observe(&update(1.0, FaceState::None, vec![])));
        assert!(taken(&slot).is_none());
    }

    #[test]
    fn a_lost_face_takes_the_picture_away_after_a_moment() {
        let slot = PreviewSlot::default();
        let mut preview = Preview::new(slot.clone());
        preview.observe(&update(1.0, FaceState::Detected, vec![crop(1)]));
        // Still within the hold: an unread picture stays.
        assert!(preview.observe(&update(1.3, FaceState::TrackingLost, vec![])));
        assert!(slot.lock().unwrap().is_some());

        assert!(!preview.observe(&update(1.4, FaceState::TrackingLost, vec![])));
        assert!(taken(&slot).is_none());
    }

    #[test]
    fn a_crop_updates_the_picture_when_the_25fps_slot_is_empty() {
        let slot = PreviewSlot::default();
        let mut preview = Preview::new(slot.clone());
        let mut empty = update(1.0, FaceState::Detected, vec![]);
        empty.crop = Some(crop(9).gray);
        assert!(preview.observe(&empty));

        let picture = taken(&slot).unwrap();
        assert_eq!(picture.bgra[..4], [9, 9, 9, 255]);
    }
}
