//! The real models on a public domain NASA portrait (see README, "Fixtures").

use std::io::ErrorKind;
use std::path::Path;
use std::process::{Command, Stdio};

use comilla_capture::{FaceState, Image, Processor, Update, SIDE};

const FACE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/face.png");
const SIZE: usize = 320;

fn portrait() -> Vec<u8> {
    let mut reader = png::Decoder::new(std::fs::File::open(Path::new(FACE)).unwrap())
        .read_info()
        .unwrap();
    let mut rgb = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut rgb).unwrap();
    assert_eq!(
        (info.width, info.height, info.color_type),
        (320, 320, png::ColorType::Rgb)
    );
    rgb
}

/// The portrait on a `width` x `SIZE` black canvas, rolled around its center and shifted.
fn posed(rgb: &[u8], width: usize, roll_degrees: f64, shift: (f64, f64)) -> Image {
    let source = Image::from_rgb(SIZE, SIZE, rgb.to_vec());
    let (sin, cos) = roll_degrees.to_radians().sin_cos();
    let half = SIZE as f64 / 2.0;
    let mut out = Vec::with_capacity(width * SIZE * 3);
    for y in 0..SIZE {
        for x in 0..width {
            let (dx, dy) = (x as f64 - half - shift.0, y as f64 - half - shift.1);
            let p = source.sample_rgb(cos * dx + sin * dy + half, -sin * dx + cos * dy + half);
            out.extend(p.map(|v| v.round() as u8));
        }
    }
    Image::from_rgb(width, SIZE, out)
}

fn run(image: &Image) -> Update {
    Processor::new().unwrap().process(0.0, image).unwrap()
}

fn difference(a: &[u8], b: &[u8]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| (a as f64 - b as f64).abs())
        .sum::<f64>()
        / a.len() as f64
}

#[test]
fn finds_the_mouth() {
    let update = run(&posed(&portrait(), SIZE, 0.0, (0.0, 0.0)));
    assert_eq!(update.state, FaceState::Detected);
    let [left, right, mouth] = update.anchors.unwrap();
    assert!(left.x < right.x && mouth.y > left.y && mouth.y > right.y);
    assert!(mouth.x > left.x && mouth.x < right.x);
    assert_eq!(update.frames.len(), 1);
    assert_eq!(update.crop.as_ref(), Some(&update.frames[0].gray));
    // A broad smile with teeth: the lips are apart.
    assert!(update.frames[0].openness > 0.05 && update.frames[0].openness < 0.5);
}

/// Stage timings without a camera: `forge test --release stage_times -- --ignored --nocapture`.
#[test]
#[ignore = "a timing report, not a check"]
fn stage_times() {
    let image = posed(&portrait(), SIZE * 16 / 9, 0.0, (0.0, 0.0));
    let mut processor = Processor::new().unwrap();
    let mut samples: [Vec<u64>; 6] = Default::default();
    for i in 0..121 {
        let started = std::time::Instant::now();
        let update = processor.process(f64::from(i) / 30.0, &image).unwrap();
        let total = started.elapsed().as_micros() as u64;
        assert_eq!(update.state, FaceState::Detected);
        // The first frame also pays for ORT's lazy setup.
        if i > 0 {
            let t = processor.last_times();
            let row = [total, t.faces_us, t.mesh_sample_us, t.mesh_infer_us, t.crop_us, t.resample_us];
            samples.iter_mut().zip(row).for_each(|(s, v)| s.push(v));
        }
    }
    let names = ["total", "faces", "mesh_sample", "mesh_infer", "crop", "resample"];
    for (name, mut s) in names.into_iter().zip(samples) {
        s.sort_unstable();
        let ms = |i: usize| s[i] as f64 / 1000.0;
        println!("{name}: p50 {:.2} ms, p95 {:.2} ms", ms(s.len() / 2), ms(s.len() * 95 / 100));
    }
}

#[test]
fn a_30fps_input_keeps_the_crop_when_the_25fps_slot_is_empty() {
    let image = posed(&portrait(), SIZE, 0.0, (0.0, 0.0));
    let mut processor = Processor::new().unwrap();
    let first = processor.process(0.0, &image).unwrap();
    assert_eq!(first.frames.len(), 1);
    assert!(first.crop.is_some());

    let second = processor.process(1.0 / 30.0, &image).unwrap();
    assert!(
        second.frames.is_empty(),
        "a 33 ms step does not complete a 40 ms slot"
    );
    assert_eq!(second.state, FaceState::Detected);
    let crop = second.crop.expect("camera-rate crop is independent of the slot");
    let d = difference(first.crop.as_ref().unwrap(), &crop);
    assert!(d < 6.0, "same face: crop mean |diff| {d}");
}

#[test]
fn crop_does_not_depend_on_roll_or_position() {
    let rgb = portrait();
    let upright = run(&posed(&rgb, SIZE, 0.0, (0.0, 0.0))).frames.remove(0);
    // What an unnormalized crop would look like after moving 24 px, for scale.
    let shifted: Vec<u8> = (0..SIDE * SIDE)
        .map(|i| upright.gray[(i + 24) % (SIDE * SIDE)])
        .collect();
    let unrelated = difference(&upright.gray, &shifted);

    for (roll, shift) in [
        (0.0, (24.0, 10.0)),
        (15.0, (0.0, 0.0)),
        (-30.0, (0.0, 0.0)),
        (45.0, (0.0, 0.0)),
    ] {
        let update = run(&posed(&rgb, SIZE, roll, shift));
        assert_eq!(update.state, FaceState::Detected, "roll {roll}");
        let got = &update.frames[0];
        let d = difference(&upright.gray, &got.gray);
        println!("roll {roll:>5} shift {shift:?}: mean |diff| {d:.2} (misaligned {unrelated:.2})");
        assert!(d < 6.0 && d < unrelated / 3.0, "roll {roll}: {d}");
        assert!(
            (got.openness - upright.openness).abs() < 0.03,
            "roll {roll}: {}",
            got.openness
        );
    }
}

#[test]
fn face_states_and_multiple_faces() {
    let rgb = portrait();
    let one = posed(&rgb, SIZE, 0.0, (0.0, 0.0));
    let blank = Image::from_rgb(SIZE, SIZE, vec![0; SIZE * SIZE * 3]);
    let mut p = Processor::new().unwrap();
    assert_eq!(p.process(0.0, &blank).unwrap().state, FaceState::None);
    assert_eq!(p.process(0.04, &one).unwrap().state, FaceState::Detected);
    let lost = p.process(0.08, &blank).unwrap();
    assert_eq!((lost.state, lost.frames.len()), (FaceState::TrackingLost, 0));
    assert_eq!(p.process(1.0, &blank).unwrap().state, FaceState::None);
    assert_eq!(p.process(1.04, &one).unwrap().state, FaceState::Detected);

    // Two faces side by side: like the Swift path, use neither.
    let mut both = Vec::new();
    for row in rgb.as_chunks::<{ SIZE * 3 }>().0 {
        both.extend_from_slice(row);
        both.extend_from_slice(row);
    }
    let two = Image::from_rgb(SIZE * 2, SIZE, both);
    assert_ne!(run(&two).state, FaceState::Detected);
}

fn on_path(bin: &str) -> bool {
    match Command::new(bin)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(status) => status.success(),
        Err(err) if err.kind() == ErrorKind::NotFound => false,
        Err(_) => false,
    }
}

/// The compiled binary on a recorded file, not just the library.
#[test]
fn fixture_binary_dumps_crops_and_trace() {
    if !on_path("ffmpeg") || !on_path("ffprobe") {
        eprintln!("skipping: ffmpeg and ffprobe are not on PATH");
        return;
    }
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fixture");
    std::fs::create_dir_all(&out).unwrap();
    let video = out.join("pan.mp4");
    let made = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-framerate",
            "30",
            "-i",
            FACE,
            "-t",
            "2",
        ])
        .args(["-vf", "rotate=0.15*sin(2*PI*t/2)", "-pix_fmt", "yuv420p"])
        .arg(&video)
        .status()
        .expect("this test needs ffmpeg and ffprobe on PATH");
    assert!(made.success());

    let run = Command::new(env!("CARGO_BIN_EXE_capture-fixture"))
        .arg(&video)
        .arg(&out)
        .output()
        .unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        "input_frames=60 face_frames=60 crops_25fps=50"
    );
    assert_eq!(
        std::fs::metadata(out.join("crops.gray")).unwrap().len(),
        50 * (SIDE * SIDE) as u64
    );
    assert_eq!(
        std::fs::read_to_string(out.join("trace.csv"))
            .unwrap()
            .lines()
            .count(),
        51
    );
}
