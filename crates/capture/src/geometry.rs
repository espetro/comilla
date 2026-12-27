//! Anchor math and crop geometry, ported from `Sources/Comilla/MouthTracker.swift`.
//! That file is the spec: keep the constants and the order of operations identical.

use std::collections::VecDeque;

use crate::image::Image;

/// Side of the mouth crop.
pub const SIDE: usize = 88;

/// A point in image pixels (top-left origin, pixel centers at +0.5) or reference coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

impl std::ops::Add for Point {
    type Output = Point;
    fn add(self, o: Point) -> Point {
        Point::new(self.x + o.x, self.y + o.y)
    }
}

impl std::ops::Sub for Point {
    type Output = Point;
    fn sub(self, o: Point) -> Point {
        Point::new(self.x - o.x, self.y - o.y)
    }
}

impl std::ops::Mul<f64> for Point {
    type Output = Point;
    fn mul(self, k: f64) -> Point {
        Point::new(self.x * k, self.y * k)
    }
}

pub(crate) fn mean(points: &[Point]) -> Point {
    if points.is_empty() {
        return Point::default();
    }
    points.iter().fold(Point::default(), |a, &b| a + b) * (1.0 / points.len() as f64)
}

fn extent(values: impl Iterator<Item = f64>) -> f64 {
    let (low, high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
        (l.min(v), h.max(v))
    });
    if low.is_finite() {
        high - low
    } else {
        0.0
    }
}

/// Reference points in the 256x256 mean face: image-left eye, image-right eye, mouth center.
pub const REFERENCE: [Point; 3] = [
    Point::new(102.07394306, 94.27230352),
    Point::new(156.36130542, 93.57815605),
    Point::new(129.31337323, 157.82299635),
];
/// Trailing smoothing window in seconds.
const WINDOW: f64 = 0.24;
/// A longer gap between frames starts a new track.
pub const MAX_GAP: f64 = 0.5;

/// The four regions MouthTracker reads, in image pixels.
#[derive(Clone, Debug)]
pub struct Face {
    pub eye_a: Vec<Point>,
    pub eye_b: Vec<Point>,
    pub outer_lips: Vec<Point>,
    pub inner_lips: Vec<Point>,
}

impl Face {
    /// Image-left eye, image-right eye, mouth center. `None` when the face is unusable.
    pub fn anchors(&self, width: usize, height: usize) -> Option<[Point; 3]> {
        if self.eye_a.is_empty()
            || self.eye_b.is_empty()
            || self.outer_lips.len() < 2
            || self.inner_lips.len() < 2
        {
            return None;
        }
        let (mut left, mut right) = (mean(&self.eye_a), mean(&self.eye_b));
        let lips: Vec<Point> = self.outer_lips.iter().chain(&self.inner_lips).copied().collect();
        let mouth = mean(&lips);
        // Order the eyes so that the mouth lies below the eye line in an upright, unmirrored face.
        let (e, m) = (right - left, mouth - left);
        if e.x * m.y - e.y * m.x < 0.0 {
            std::mem::swap(&mut left, &mut right);
        }
        let in_image =
            mouth.x >= 0.0 && mouth.y >= 0.0 && mouth.x <= width as f64 && mouth.y <= height as f64;
        let apart = (right - left).x.hypot((right - left).y);
        (in_image && apart >= 1.0).then_some([left, right, mouth])
    }
}

/// x' = [a -b; b a] x + t, fitted by least squares (no reflection).
#[derive(Clone, Copy, Debug)]
pub struct Similarity {
    a: f64,
    b: f64,
    t: Point,
}

impl Similarity {
    pub fn fit(source: &[Point], target: &[Point]) -> Self {
        let (sm, tm) = (mean(source), mean(target));
        let (mut dot, mut cross, mut norm) = (0.0, 0.0, 0.0);
        for (&s, &d) in source.iter().zip(target) {
            let (p, q) = (s - sm, d - tm);
            dot += p.x * q.x + p.y * q.y;
            cross += p.x * q.y - p.y * q.x;
            norm += p.x * p.x + p.y * p.y;
        }
        let a = if norm > 0.0 { dot / norm } else { 1.0 };
        let b = if norm > 0.0 { cross / norm } else { 0.0 };
        let t = tm - Point::new(a * sm.x - b * sm.y, b * sm.x + a * sm.y);
        Self { a, b, t }
    }

    pub fn apply(&self, p: Point) -> Point {
        Point::new(self.a * p.x - self.b * p.y, self.b * p.x + self.a * p.y) + self.t
    }

    pub fn invert(&self, p: Point) -> Point {
        let q = p - self.t;
        let scale = self.a * self.a + self.b * self.b;
        Point::new(
            (self.a * q.x + self.b * q.y) / scale,
            (-self.b * q.x + self.a * q.y) / scale,
        )
    }
}

/// One mouth crop before resampling.
pub struct Crop {
    /// Row-major 88x88 grayscale, full range.
    pub gray: [u8; SIDE * SIDE],
    /// Inner lip gap divided by outer mouth width.
    pub openness: f64,
}

/// Temporal smoothing plus crop. One instance per frame stream.
#[derive(Default)]
pub struct Tracker {
    history: VecDeque<(f64, [Point; 3])>,
}

impl Tracker {
    /// Returns the crop for one frame, or `None` when there is no usable face.
    pub fn update(&mut self, image: &Image, time: f64, face: Option<&Face>) -> Option<Crop> {
        let found = face.and_then(|f| Some((f, f.anchors(image.width(), image.height())?)));
        let Some((face, anchors)) = found else {
            self.history.clear();
            return None;
        };

        let transform = self.transform(time, anchors);
        let center = transform.1;
        let transform = transform.0;

        let inner = face.inner_lips.iter().map(|&p| transform.apply(p));
        let outer = face.outer_lips.iter().map(|&p| transform.apply(p));
        let width = extent(outer.map(|p| p.x));
        if width <= 0.0 {
            return None;
        }
        let openness = extent(inner.map(|p| p.y)) / width;
        Some(Crop {
            gray: crop(image, center, &transform),
            openness,
        })
    }

    /// Smoothed image-to-reference transform and the mouth center in reference coordinates.
    pub fn transform(&mut self, time: f64, anchors: [Point; 3]) -> (Similarity, Point) {
        if let Some(&(last, _)) = self.history.back() {
            if time <= last || time - last > MAX_GAP {
                self.history.clear();
            }
        }
        self.history.push_back((time, anchors));
        self.history.retain(|&(t, _)| time - t <= WINDOW);

        // Average the anchors over the window, then move them onto the current frame.
        let count = self.history.len() as f64;
        let mut smoothed = [Point::default(); 3];
        for (_, points) in &self.history {
            for i in 0..3 {
                smoothed[i] = smoothed[i] + points[i];
            }
        }
        let smoothed = smoothed.map(|p| p * (1.0 / count));
        let shift = mean(&anchors) - mean(&smoothed);
        let smoothed = smoothed.map(|p| p + shift);

        let transform = Similarity::fit(&smoothed, &REFERENCE);
        (transform, transform.apply(smoothed[2]))
    }
}

/// Samples the 88x88 patch around `center` (reference coordinates) with bilinear filtering.
/// Pixels outside the frame are black, as with cv2.BORDER_CONSTANT.
pub fn crop(image: &Image, center: Point, transform: &Similarity) -> [u8; SIDE * SIDE] {
    let origin = center - Point::new(SIDE as f64 / 2.0, SIDE as f64 / 2.0);
    let mut out = [0u8; SIDE * SIDE];
    for row in 0..SIDE {
        for column in 0..SIDE {
            let p = origin + Point::new(column as f64 + 0.5, row as f64 + 0.5);
            let source = transform.invert(p) - Point::new(0.5, 0.5);
            out[row * SIDE + column] = image.sample_luma(source.x, source.y);
        }
    }
    out
}
