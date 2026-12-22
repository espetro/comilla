//! Camera or video frames to 88x88 grayscale mouth crops at 25 fps.
//!
//! `Pipeline`, `VideoFile` and the MediaPipe landmark path are platform-neutral.
//! Live camera is `camera::Camera` on every desktop OS: AVFoundation on macOS,
//! nokhwa (Media Foundation / V4L2) on Windows and Linux.

pub mod camera_fmt;
pub mod geometry;
pub mod image;
pub mod landmarks;
pub mod mjpeg;
pub mod resample;
pub mod video;

#[cfg(target_os = "macos")]
pub mod camera;

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod camera_nokhwa;

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub mod camera {
    pub use crate::camera_nokhwa::*;
}

use anyhow::Result;

pub use geometry::{Point, SIDE};
pub use image::Image;

/// One normalized mouth crop for lip reading.
#[derive(Clone, Debug, PartialEq)]
pub struct MouthFrame {
    /// 88x88 row-major grayscale bytes, full range. Mouth centered, upright, unmirrored.
    pub gray: [u8; SIDE * SIDE],
    /// Inner lip gap divided by mouth width. Gates movement; not a model input.
    pub openness: f32,
    /// The 25 fps slot this frame fills, in seconds of the source clock.
    pub timestamp: f64,
}

/// What the UI needs to know about the face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceState {
    /// No face has been visible recently.
    None,
    Detected,
    /// A face was visible less than 0.5 s ago.
    TrackingLost,
}

/// The result of one input frame.
#[derive(Clone, Debug)]
pub struct Update {
    pub timestamp: f64,
    pub state: FaceState,
    /// Zero or more 25 fps frames completed by this input. Empty unless `state` is `Detected`.
    pub frames: Vec<MouthFrame>,
    /// Image-left eye, image-right eye and mouth center in source pixels, for parity checks.
    pub anchors: Option<[Point; 3]>,
}

/// A camera or a recording that delivers raw frames with timestamps.
pub trait FrameSource {
    /// Blocks for the next frame. `Ok(None)` ends the stream.
    fn next_frame(&mut self) -> Result<Option<(f64, Image)>>;
}

/// A stream of mouth crops and face states.
pub trait CaptureSource {
    /// Blocks for the next update. `Ok(None)` ends the stream.
    fn next_update(&mut self) -> Result<Option<Update>>;
}

/// Landmarks, smoothing, crop and resampling on top of any [`FrameSource`].
pub struct Pipeline<S> {
    source: S,
    processor: Processor,
}

impl<S: FrameSource> Pipeline<S> {
    pub fn new(source: S) -> Result<Self> {
        Ok(Self {
            source,
            processor: Processor::new()?,
        })
    }
}

impl<S: FrameSource> CaptureSource for Pipeline<S> {
    fn next_update(&mut self) -> Result<Option<Update>> {
        match self.source.next_frame()? {
            Some((time, image)) => self.processor.process(time, &image).map(Some),
            None => Ok(None),
        }
    }
}

/// Per-stream state. One instance per frame stream.
pub struct Processor {
    landmarker: landmarks::Landmarker,
    tracker: geometry::Tracker,
    resampler: resample::Resampler<([u8; SIDE * SIDE], f32)>,
    last_face: Option<f64>,
}

impl Processor {
    pub fn new() -> Result<Self> {
        Ok(Self {
            landmarker: landmarks::Landmarker::new()?,
            tracker: Default::default(),
            resampler: Default::default(),
            last_face: None,
        })
    }

    pub fn process(&mut self, time: f64, image: &Image) -> Result<Update> {
        let face = self
            .landmarker
            .detect(image)?
            .map(|p| landmarks::face_from_mesh(&p));
        let anchors = face
            .as_ref()
            .and_then(|f| f.anchors(image.width(), image.height()));
        let Some(crop) = self.tracker.update(image, time, face.as_ref()) else {
            self.resampler.reset();
            let recent = self
                .last_face
                .is_some_and(|t| time >= t && time - t <= geometry::MAX_GAP);
            let state = if recent {
                FaceState::TrackingLost
            } else {
                FaceState::None
            };
            return Ok(Update {
                timestamp: time,
                state,
                frames: Vec::new(),
                anchors: None,
            });
        };
        self.last_face = Some(time);
        let frames = self
            .resampler
            .push(time, (crop.gray, crop.openness as f32))
            .into_iter()
            .map(|(timestamp, (gray, openness))| MouthFrame {
                gray,
                openness,
                timestamp,
            })
            .collect();
        Ok(Update {
            timestamp: time,
            state: FaceState::Detected,
            frames,
            anchors,
        })
    }
}
