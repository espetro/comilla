//! Anchor math and crop geometry on synthetic landmarks. No models involved.

use comilla_capture::geometry::{crop, Face, Similarity, Tracker, REFERENCE};
use comilla_capture::image::{Color, Image};
use comilla_capture::resample::Resampler;
use comilla_capture::{Point, SIDE};

fn close(a: Point, b: Point) {
    assert!(
        (a.x - b.x).abs() < 1e-9 && (a.y - b.y).abs() < 1e-9,
        "{a:?} != {b:?}"
    );
}

/// Rotates by `angle`, scales, then shifts. The pose of a synthetic face.
fn pose(p: Point, angle: f64, scale: f64, shift: Point) -> Point {
    let (s, c) = angle.sin_cos();
    Point::new(c * p.x - s * p.y, s * p.x + c * p.y) * scale + shift
}

/// A face whose anchors are the posed mean face, with lips `gap` high and `width` wide.
fn face(gap: f64, width: f64, at: impl Fn(Point) -> Point) -> Face {
    let [left, right, mouth] = REFERENCE;
    let ring = |c: Point, w: f64, h: f64| {
        [(-0.5, 0.0), (0.0, -0.5), (0.5, 0.0), (0.0, 0.5)]
            .map(|(x, y)| at(c + Point::new(x * w, y * h)))
            .to_vec()
    };
    Face {
        eye_a: ring(left, 10.0, 4.0),
        eye_b: ring(right, 10.0, 4.0),
        outer_lips: ring(mouth, width, gap + 6.0),
        inner_lips: ring(mouth, width - 8.0, gap),
    }
}

/// Luma varies smoothly with position so any geometric error shows.
fn gradient(width: usize, height: usize) -> Image {
    let luma = (0..width * height)
        .map(|i| ((i % width) / 2 + (i / width) / 3) as u8)
        .collect();
    Image::new(width, height, luma, Color::Gray)
}

#[test]
fn similarity_recovers_a_pose_and_inverts() {
    let source = REFERENCE.map(|p| pose(p, 0.4, 2.5, Point::new(31.0, -7.0)));
    let t = Similarity::fit(&source, &REFERENCE);
    for (s, r) in source.iter().zip(REFERENCE) {
        close(t.apply(*s), r);
        close(t.invert(r), *s);
    }
}

#[test]
fn eyes_are_ordered_by_the_mouth_not_by_the_caller() {
    let mut f = face(6.0, 40.0, |p| p);
    let normal = f.anchors(256, 256).unwrap();
    std::mem::swap(&mut f.eye_a, &mut f.eye_b);
    assert_eq!(f.anchors(256, 256).unwrap(), normal);
    close(normal[0], REFERENCE[0]);
    close(normal[1], REFERENCE[1]);
    close(normal[2], REFERENCE[2]);
}

#[test]
fn unusable_faces_are_rejected() {
    assert!(face(6.0, 40.0, |p| p + Point::new(500.0, 0.0))
        .anchors(256, 256)
        .is_none());
    let mut f = face(6.0, 40.0, |p| p);
    f.eye_b = f.eye_a.clone();
    assert!(f.anchors(256, 256).is_none());
}

#[test]
fn openness_is_inner_gap_over_outer_width_at_any_pose() {
    let image = gradient(640, 480);
    for (angle, scale) in [(0.0, 1.0), (0.5, 2.0), (-0.3, 1.5)] {
        let f = face(10.0, 40.0, |p| pose(p, angle, scale, Point::new(120.0, 40.0)));
        let c = Tracker::default().update(&image, 0.0, Some(&f)).unwrap();
        assert!((c.openness - 0.25).abs() < 1e-9, "{}", c.openness);
    }
}

#[test]
fn a_mean_face_crop_is_the_pixels_around_the_mouth() {
    let image = gradient(256, 256);
    let t = Similarity::fit(&REFERENCE, &REFERENCE);
    let out = crop(&image, Point::new(128.0, 160.0), &t);
    for row in 0..SIDE {
        for column in 0..SIDE {
            let expected = image.sample_luma((128 - 44 + column) as f64, (160 - 44 + row) as f64);
            assert_eq!(out[row * SIDE + column], expected, "row {row} column {column}");
        }
    }
}

#[test]
fn outside_the_frame_is_black() {
    let image = Image::new(8, 8, vec![200; 64], Color::Gray);
    let t = Similarity::fit(&REFERENCE, &REFERENCE);
    let out = crop(&image, Point::new(0.0, 0.0), &t);
    assert_eq!(out[0], 0);
    assert_eq!(out[44 * SIDE + 44], 200);
}

#[test]
fn smoothing_averages_shape_but_follows_the_current_position() {
    let at = |scale: f64, dx: f64| REFERENCE.map(|p| pose(p, 0.0, scale, Point::new(dx, 0.0)));
    let mut tracker = Tracker::default();
    tracker.transform(0.0, at(1.0, 0.0));
    // Position only moves: the mouth stays centred on the current frame.
    let (t, center) = tracker.transform(0.1, at(1.0, 50.0));
    close(t.invert(center), at(1.0, 50.0)[2]);
    close(center, REFERENCE[2]);

    // A sudden size change is averaged with the window...
    let (t, _) = tracker.transform(0.2, at(2.0, 0.0));
    let span = t.apply(at(2.0, 0.0)[1]).x - t.apply(at(2.0, 0.0)[0]).x;
    let reference = REFERENCE[1].x - REFERENCE[0].x;
    assert!((span / reference - 1.5).abs() < 0.01, "{}", span / reference);
}

#[test]
fn history_older_than_the_window_or_after_a_gap_is_dropped() {
    let at = |scale: f64| REFERENCE.map(|p| pose(p, 0.0, scale, Point::default()));
    let span = |t: Similarity| t.apply(at(2.0)[1]).x - t.apply(at(2.0)[0]).x;
    let reference = REFERENCE[1].x - REFERENCE[0].x;
    for later in [0.25, 0.9, -1.0] {
        let mut tracker = Tracker::default();
        tracker.transform(0.0, at(1.0));
        let (t, _) = tracker.transform(later, at(2.0));
        assert!((span(t) - reference).abs() < 1e-9, "history survived at {later}");
    }
}

#[test]
fn thirty_fps_becomes_twenty_five_with_nearest_frames() {
    let mut r = Resampler::default();
    let out: Vec<(f64, u32)> = (0..31).flat_map(|i| r.push(i as f64 / 30.0, i)).collect();
    assert_eq!(out.len(), 26);
    for (slot, (time, source)) in out.iter().enumerate() {
        assert!((time - slot as f64 * 0.04).abs() < 1e-9);
        assert!((*source as f64 / 30.0 - time).abs() <= 0.5 / 30.0 + 1e-9);
    }
}

#[test]
fn a_gap_or_reset_is_not_bridged() {
    let mut r = Resampler::default();
    r.push(0.0, 1);
    assert_eq!(r.push(0.5, 2), [(0.5, 2)]);
    r.reset();
    assert_eq!(r.push(0.6, 3), [(0.6, 3)]);
}
