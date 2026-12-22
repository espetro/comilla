//! Runs a recorded video through the pipeline and dumps the crops and the openness trace.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use comilla_capture::{video::VideoFile, CaptureSource, Pipeline};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let (Some(video), Some(out), None) = (args.next(), args.next(), args.next()) else {
        eprintln!("usage: capture-fixture <video> <out-dir>");
        std::process::exit(2);
    };
    std::fs::create_dir_all(&out).context("create output directory")?;
    let create = |name: &str| File::create(out.join(name)).map(BufWriter::new);
    let mut crops = create("crops.gray")?;
    let mut trace = create("trace.csv")?;
    let mut anchors = create("anchors.csv")?;
    writeln!(trace, "timestamp,openness")?;
    writeln!(
        anchors,
        "timestamp,state,left_x,left_y,right_x,right_y,mouth_x,mouth_y"
    )?;

    let mut pipeline = Pipeline::new(VideoFile::open(&video)?)?;
    let (mut inputs, mut faces, mut frames) = (0, 0, 0);
    while let Some(update) = pipeline.next_update()? {
        inputs += 1;
        write!(anchors, "{:.6},{:?}", update.timestamp, update.state)?;
        match update.anchors {
            Some(points) => {
                faces += 1;
                for p in points {
                    write!(anchors, ",{:.3},{:.3}", p.x, p.y)?;
                }
            }
            None => write!(anchors, ",,,,,,")?,
        }
        writeln!(anchors)?;
        for frame in update.frames {
            frames += 1;
            crops.write_all(&frame.gray)?;
            writeln!(trace, "{:.6},{:.5}", frame.timestamp, frame.openness)?;
        }
    }
    crops.flush()?;
    trace.flush()?;
    anchors.flush()?;
    println!("input_frames={inputs} face_frames={faces} crops_25fps={frames}");
    Ok(())
}
