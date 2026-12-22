//! BlazeFace short range plus Face Mesh V2 in ONNX Runtime, wired like MediaPipe's graph.


use std::time::Instant;

use anyhow::{ensure, Result};
use ort::{environment::Environment, session::Session, value::Tensor};
use sha2::{Digest, Sha256};

use crate::geometry::{mean, Face, Point};
use crate::image::Image;

const DETECTOR: &[u8] = include_bytes!("../models/face_detector.onnx");
const MESH: &[u8] = include_bytes!("../models/face_landmarks_detector.onnx");
pub const DETECTOR_SHA256: &str = "d22cc3db85502e116aaea68e1f208079f564768873e33e8c04f545bcc3b36a28";
pub const MESH_SHA256: &str = "4a6bb2d20345c2a80d827d723ef1b7029dfc2ee152a479b7f86d58dccbad016a";

const DETECTOR_SIDE: usize = 128;
const MESH_SIDE: usize = 256;
const POINTS: usize = 478;
const ANCHORS: usize = 896;
/// MediaPipe defaults for detection and face presence.
const MIN_SCORE: f64 = 0.5;
const MIN_PRESENCE: f64 = 0.5;
const NMS_IOU: f64 = 0.3;
/// The face crop is 1.5 times the long side of the face: 25% margin on each side.
const ROI_SCALE: f64 = 1.5;

/// Face Mesh indices. Eye contours and lip rings, matching Vision's four regions.
pub const EYE_A: [usize; 16] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
pub const EYE_B: [usize; 16] = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
];
pub const OUTER_LIPS: [usize; 20] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
];
pub const INNER_LIPS: [usize; 20] = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
];
/// Outer eye corners, image-left then image-right; they give the head roll.
const CORNERS: [usize; 2] = [33, 263];

/// A rotated square in image pixels.
#[derive(Clone, Copy, Debug)]
pub struct Roi {
    pub center: Point,
    pub size: f64,
    /// Radians, clockwise on screen (y points down).
    pub angle: f64,
}

impl Roi {
    /// Maps coordinates relative to the square (-0.5..0.5) to image pixels.
    fn to_image(self, u: f64, v: f64) -> Point {
        let (sin, cos) = self.angle.sin_cos();
        self.center + Point::new(cos * u - sin * v, sin * u + cos * v) * self.size
    }
}

#[derive(Clone, Copy, Debug)]
struct Detection {
    score: f64,
    /// min x, min y, max x, max y in image pixels.
    bounds: [f64; 4],
    /// Image-left eye and image-right eye of an unmirrored upright face.
    eyes: [Point; 2],
}

pub struct Landmarker {
    detector: Session,
    mesh: Session,
    /// Face crop for the next frame, from the previous frame's landmarks.
    tracked: Option<Roi>,
    faces_us: u64,
    mesh_us: u64,
    mesh_sample_us: u64,
    mesh_infer_us: u64,
}

fn session(env: &Environment, model: &[u8], expected: &str) -> Result<Session> {
    let actual: String = Sha256::digest(model).iter().map(|b| format!("{b:02x}")).collect();
    ensure!(
        actual == expected,
        "model hash {actual} does not match pinned {expected}"
    );
    // Both models are tiny; a thread per core only adds contention on a busy desktop.
    Ok(Session::builder(env)?
        .with_intra_threads(1)
        .map_err(ort::Error::<()>::from)?
        .commit_from_memory(model)?)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-100.0, 100.0)).exp())
}

fn elapsed_us(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

impl Landmarker {
    pub fn new() -> Result<Self> {
        let env = comilla_ort_env::environment()?;
        Ok(Self {
            detector: session(&env, DETECTOR, DETECTOR_SHA256)?,
            mesh: session(&env, MESH, MESH_SHA256)?,
            tracked: None,
            faces_us: 0,
            mesh_us: 0,
            mesh_sample_us: 0,
            mesh_infer_us: 0,
        })
    }

    pub(crate) fn last_faces_us(&self) -> u64 {
        self.faces_us
    }

    pub(crate) fn last_mesh_us(&self) -> u64 {
        self.mesh_us
    }

    pub(crate) fn last_mesh_sample_us(&self) -> u64 {
        self.mesh_sample_us
    }

    pub(crate) fn last_mesh_infer_us(&self) -> u64 {
        self.mesh_infer_us
    }

    /// The mesh for the only face in view. `None` when there is no face or more than one,
    /// like the Swift path's `results.count == 1`.
    pub fn detect(&mut self, image: &Image) -> Result<Option<Vec<Point>>> {
        let started = Instant::now();
        let detections = self.faces(image)?;
        self.faces_us = elapsed_us(started);
        if detections.len() > 1 {
            self.tracked = None;
            self.mesh_us = 0;
            self.mesh_sample_us = 0;
            self.mesh_infer_us = 0;
            return Ok(None);
        }
        self.mesh_sample_us = 0;
        self.mesh_infer_us = 0;
        let meshed = Instant::now();
        let mut points = None;
        if let Some(roi) = self.tracked {
            points = self.landmarks(image, roi)?;
        }
        if points.is_none() {
            if let Some(d) = detections.first() {
                let [x0, y0, x1, y1] = d.bounds;
                let eyes = d.eyes[1] - d.eyes[0];
                let roi = Roi {
                    center: Point::new((x0 + x1) / 2.0, (y0 + y1) / 2.0),
                    size: (x1 - x0).max(y1 - y0) * ROI_SCALE,
                    angle: eyes.y.atan2(eyes.x),
                };
                points = self.landmarks(image, roi)?;
            }
        }
        self.mesh_us = elapsed_us(meshed);
        self.tracked = points.as_deref().map(roi_from_landmarks);
        Ok(points)
    }

    fn faces(&mut self, image: &Image) -> Result<Vec<Detection>> {
        // Letterbox into the square input, values in [-1, 1].
        let side = DETECTOR_SIDE as f64;
        let long = image.width().max(image.height()) as f64;
        let pad = Point::new(
            (long - image.width() as f64) / 2.0,
            (long - image.height() as f64) / 2.0,
        );
        let mut input = vec![0f32; DETECTOR_SIDE * DETECTOR_SIDE * 3];
        for row in 0..DETECTOR_SIDE {
            for column in 0..DETECTOR_SIDE {
                let x = (column as f64 + 0.5) / side * long - pad.x - 0.5;
                let y = (row as f64 + 0.5) / side * long - pad.y - 0.5;
                let rgb = image.sample_rgb(x, y);
                for c in 0..3 {
                    input[(row * DETECTOR_SIDE + column) * 3 + c] = (rgb[c] / 127.5 - 1.0) as f32;
                }
            }
        }
        let input = Tensor::from_array(([1usize, DETECTOR_SIDE, DETECTOR_SIDE, 3], input))?;
        let outputs = self.detector.run(ort::inputs!["input" => input])?;
        let (_, boxes) = outputs["regressors"].try_extract_tensor::<f32>()?;
        let (_, scores) = outputs["classificators"].try_extract_tensor::<f32>()?;
        ensure!(
            boxes.len() == ANCHORS * 16 && scores.len() == ANCHORS,
            "unexpected detector output"
        );

        let mut found = Vec::new();
        for (i, anchor) in anchors().enumerate() {
            let score = sigmoid(scores[i] as f64);
            if score < MIN_SCORE {
                continue;
            }
            let raw = &boxes[i * 16..(i + 1) * 16];
            let at = |x: f32, y: f32| {
                Point::new(x as f64 / side + anchor.x, y as f64 / side + anchor.y) * long - pad
            };
            let center = at(raw[0], raw[1]);
            let half = Point::new(raw[2] as f64, raw[3] as f64) * (long / side / 2.0);
            found.push(Detection {
                score,
                bounds: [
                    center.x - half.x,
                    center.y - half.y,
                    center.x + half.x,
                    center.y + half.y,
                ],
                eyes: [at(raw[4], raw[5]), at(raw[6], raw[7])],
            });
        }
        Ok(weighted_nms(found))
    }

    fn landmarks(&mut self, image: &Image, roi: Roi) -> Result<Option<Vec<Point>>> {
        let side = MESH_SIDE as f64;
        let sampled = Instant::now();
        let mut input = vec![0f32; MESH_SIDE * MESH_SIDE * 3];
        for row in 0..MESH_SIDE {
            for column in 0..MESH_SIDE {
                let p = roi.to_image(
                    (column as f64 + 0.5) / side - 0.5,
                    (row as f64 + 0.5) / side - 0.5,
                );
                let rgb = image.sample_rgb(p.x - 0.5, p.y - 0.5);
                for c in 0..3 {
                    input[(row * MESH_SIDE + column) * 3 + c] = (rgb[c] / 255.0) as f32;
                }
            }
        }
        self.mesh_sample_us += elapsed_us(sampled);
        let inferred = Instant::now();
        let input = Tensor::from_array(([1usize, MESH_SIDE, MESH_SIDE, 3], input))?;
        let outputs = self.mesh.run(ort::inputs!["input_12" => input])?;
        self.mesh_infer_us += elapsed_us(inferred);
        let (_, raw) = outputs["Identity"].try_extract_tensor::<f32>()?;
        let (_, presence) = outputs["Identity_1"].try_extract_tensor::<f32>()?;
        ensure!(
            raw.len() == POINTS * 3 && !presence.is_empty(),
            "unexpected mesh output"
        );
        if sigmoid(presence[0] as f64) < MIN_PRESENCE {
            return Ok(None);
        }
        Ok(Some(
            raw.as_chunks::<3>()
                .0
                .iter()
                .map(|p| roi.to_image(p[0] as f64 / side - 0.5, p[1] as f64 / side - 0.5))
                .collect(),
        ))
    }
}

/// The four regions MouthTracker reads.
pub fn face_from_mesh(points: &[Point]) -> Face {
    let pick = |ids: &[usize]| ids.iter().map(|&i| points[i]).collect();
    Face {
        eye_a: pick(&EYE_A),
        eye_b: pick(&EYE_B),
        outer_lips: pick(&OUTER_LIPS),
        inner_lips: pick(&INNER_LIPS),
    }
}

/// The next face crop: the landmarks' bounding box in the frame rotated by the eye line.
pub fn roi_from_landmarks(points: &[Point]) -> Roi {
    let eyes = points[CORNERS[1]] - points[CORNERS[0]];
    let angle = eyes.y.atan2(eyes.x);
    let (sin, cos) = angle.sin_cos();
    let origin = mean(points);
    let (mut low, mut high) = (Point::new(f64::MAX, f64::MAX), Point::new(f64::MIN, f64::MIN));
    for &p in points {
        let d = p - origin;
        let r = Point::new(cos * d.x + sin * d.y, -sin * d.x + cos * d.y);
        low = Point::new(low.x.min(r.x), low.y.min(r.y));
        high = Point::new(high.x.max(r.x), high.y.max(r.y));
    }
    let mid = (low + high) * 0.5;
    Roi {
        center: origin + Point::new(cos * mid.x - sin * mid.y, sin * mid.x + cos * mid.y),
        size: (high.x - low.x).max(high.y - low.y) * ROI_SCALE,
        angle,
    }
}

/// BlazeFace short-range anchor centers: 16x16 with 2 per cell, then 8x8 with 6 per cell.
fn anchors() -> impl Iterator<Item = Point> {
    [(16usize, 2usize), (8, 6)].into_iter().flat_map(|(grid, count)| {
        (0..grid * grid * count).map(move |i| {
            let cell = i / count;
            Point::new(
                ((cell % grid) as f64 + 0.5) / grid as f64,
                ((cell / grid) as f64 + 0.5) / grid as f64,
            )
        })
    })
}

fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let area = |r: &[f64; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let union = area(a) + area(b) - w * h;
    if union > 0.0 {
        w * h / union
    } else {
        0.0
    }
}

/// MediaPipe's weighted non-maximum suppression: overlapping boxes are score-averaged.
fn weighted_nms(mut found: Vec<Detection>) -> Vec<Detection> {
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = Vec::new();
    while let Some(first) = found.first().copied() {
        let (group, rest): (Vec<_>, Vec<_>) = found
            .into_iter()
            .partition(|d| iou(&first.bounds, &d.bounds) > NMS_IOU || d.bounds == first.bounds);
        found = rest;
        let total: f64 = group.iter().map(|d| d.score).sum();
        let average =
            |f: &dyn Fn(&Detection) -> f64| group.iter().map(|d| f(d) * d.score).sum::<f64>() / total;
        out.push(Detection {
            score: first.score,
            bounds: std::array::from_fn(|i| average(&|d| d.bounds[i])),
            eyes: std::array::from_fn(|i| Point::new(average(&|d| d.eyes[i].x), average(&|d| d.eyes[i].y))),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_layout_matches_blazeface_short_range() {
        let all: Vec<_> = anchors().collect();
        assert_eq!(all.len(), ANCHORS);
        assert_eq!(all[0], Point::new(1.0 / 32.0, 1.0 / 32.0));
        assert_eq!(all[1], all[0]);
        assert_eq!(all[512], Point::new(1.0 / 16.0, 1.0 / 16.0));
        assert_eq!(all[517], all[512]);
    }

    #[test]
    fn nms_merges_overlaps_and_keeps_separate_faces() {
        let d = |x: f64, score| Detection {
            score,
            bounds: [x, 0.0, x + 10.0, 10.0],
            eyes: [Point::new(x, 0.0); 2],
        };
        assert_eq!(
            weighted_nms(vec![d(0.0, 0.9), d(1.0, 0.6), d(50.0, 0.8)]).len(),
            2
        );
    }
}
