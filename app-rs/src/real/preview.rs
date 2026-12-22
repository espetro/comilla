//! Copies the camera frames on their way to the crop pipeline into small preview pictures.

use std::sync::{Arc, Mutex, PoisonError};

use comilla_capture::FrameSource;
use comilla_capture::image::Image;

use crate::backends::PreviewFrame;

const WIDTH: usize = 320;

/// The newest picture nobody has read yet.
pub type PreviewSlot = Arc<Mutex<Option<PreviewFrame>>>;

/// Passes frames and timestamps through untouched, on the capture thread.
pub struct Tap<S> {
    source: S,
    slot: PreviewSlot,
}

impl<S> Tap<S> {
    pub fn new(source: S, slot: PreviewSlot) -> Self {
        Self { source, slot }
    }
}

impl<S: FrameSource> FrameSource for Tap<S> {
    fn next_frame(&mut self) -> anyhow::Result<Option<(f64, Image)>> {
        let frame = self.source.next_frame()?;
        if let Some((_, image)) = &frame {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            // Only the UI's pace is worth scaling for.
            if slot.is_none() {
                *slot = Some(downscale(image));
            }
        }
        Ok(frame)
    }
}

/// Mirrored, as people expect to see themselves. The crop pipeline keeps the unmirrored frame.
fn downscale(image: &Image) -> PreviewFrame {
    let width = image.width().min(WIDTH);
    let height = (image.height() * width / image.width().max(1)).max(1);
    let step_x = image.width() as f64 / width as f64;
    let step_y = image.height() as f64 / height as f64;
    let mut bgra = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let source_y = (y as f64 + 0.5) * step_y - 0.5;
        for x in (0..width).rev() {
            let source_x = (x as f64 + 0.5) * step_x - 0.5;
            let [r, g, b] = image
                .sample_rgb(source_x, source_y)
                .map(|v| v.round() as u8);
            bgra.extend([b, g, r, 255]);
        }
    }
    PreviewFrame {
        width: width as u32,
        height: height as u32,
        bgra,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Frames(Vec<(f64, Image)>);

    impl FrameSource for Frames {
        fn next_frame(&mut self) -> anyhow::Result<Option<(f64, Image)>> {
            Ok(self.0.pop())
        }
    }

    fn red_then_blue() -> Image {
        Image::from_rgb(2, 1, vec![255, 0, 0, 0, 0, 255])
    }

    #[test]
    fn frames_pass_through_and_the_preview_is_mirrored_bgra() {
        let slot = PreviewSlot::default();
        let mut tap = Tap::new(Frames(vec![(1.5, red_then_blue())]), slot.clone());

        let (timestamp, image) = tap.next_frame().unwrap().unwrap();
        assert_eq!(timestamp, 1.5);
        assert_eq!(image.sample_rgb(0.0, 0.0), [255.0, 0.0, 0.0]);

        let preview = slot.lock().unwrap().take().unwrap();
        assert_eq!((preview.width, preview.height), (2, 1));
        assert_eq!(preview.bgra, [255, 0, 0, 255, 0, 0, 255, 255]);
        assert!(tap.next_frame().unwrap().is_none());
        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn large_frames_are_scaled_down() {
        let preview = downscale(&Image::from_rgb(1280, 720, vec![9; 1280 * 720 * 3]));
        assert_eq!((preview.width, preview.height), (320, 180));
        assert_eq!(preview.bgra.len(), 320 * 180 * 4);
    }
}
