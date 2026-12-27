//! Dumps per-frame landmark region centroids and anchors for landmark-parity studies.
//! Companion to `capture-fixture`, which only writes the three anchors.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use comilla_capture::geometry::{Point, Tracker, SIDE};
use comilla_capture::landmarks::{face_from_mesh, Landmarker};
use comilla_capture::resample::Resampler;
use comilla_capture::video::VideoFile;
use comilla_capture::FrameSource;

fn centroid(points: &[Point]) -> Option<(f64, f64)> {
    (!points.is_empty()).then(|| {
        let n = points.len() as f64;
        (
            points.iter().map(|p| p.x).sum::<f64>() / n,
            points.iter().map(|p| p.y).sum::<f64>() / n,
        )
    })
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let (Some(video), Some(out), None) = (args.next(), args.next(), args.next()) else {
        eprintln!("usage: capture-landmarks <video> <out-dir>");
        std::process::exit(2);
    };
    std::fs::create_dir_all(&out).context("create output directory")?;
    let mut landmarks_csv = BufWriter::new(File::create(out.join("landmarks.csv"))?);
    let mut crops = BufWriter::new(File::create(out.join("crops.gray"))?);
    let mut trace = BufWriter::new(File::create(out.join("trace.csv"))?);
    writeln!(
        landmarks_csv,
        "timestamp,state,eye_a_x,eye_a_y,eye_b_x,eye_b_y,outer_x,outer_y,inner_x,inner_y,left_x,left_y,right_x,right_y,mouth_x,mouth_y"
    )?;
    writeln!(trace, "timestamp,openness")?;

    let mut source = VideoFile::open(&video)?;
    let mut landmarker = Landmarker::new()?;
    let mut tracker = Tracker::default();
    let mut resampler = Resampler::<([u8; SIDE * SIDE], f32)>::default();
    let (mut inputs, mut faces, mut frames) = (0, 0, 0);

    while let Some((time, image)) = source.next_frame()? {
        inputs += 1;
        let face = landmarker
            .detect(&image)?
            .as_deref()
            .map(face_from_mesh);
        let anchors = face
            .as_ref()
            .and_then(|f| f.anchors(image.width(), image.height()));
        write!(
            landmarks_csv,
            "{time:.6},{}",
            if face.is_some() { "Detected" } else { "None" }
        )?;
        match &face {
            Some(f) => {
                faces += 1;
                for points in [&f.eye_a, &f.eye_b, &f.outer_lips, &f.inner_lips] {
                    match centroid(points) {
                        Some((x, y)) => write!(landmarks_csv, ",{x:.3},{y:.3}")?,
                        None => write!(landmarks_csv, ",,")?,
                    }
                }
            }
            None => write!(landmarks_csv, ",,,,,,,,")?,
        }
        match anchors {
            Some([l, r, m]) => writeln!(
                landmarks_csv,
                ",{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
                l.x, l.y, r.x, r.y, m.x, m.y
            )?,
            None => writeln!(landmarks_csv, ",,,,,,")?,
        }

        match tracker.update(&image, time, face.as_ref()) {
            Some(crop) => {
                for (timestamp, (gray, openness)) in
                    resampler.push(time, (crop.gray, crop.openness as f32))
                {
                    frames += 1;
                    crops.write_all(&gray)?;
                    writeln!(trace, "{timestamp:.6},{openness:.5}")?;
                }
            }
            None => resampler.reset(),
        }
    }
    crops.flush()?;
    trace.flush()?;
    landmarks_csv.flush()?;
    println!("input_frames={inputs} face_frames={faces} crops_25fps={frames}");
    Ok(())
}
