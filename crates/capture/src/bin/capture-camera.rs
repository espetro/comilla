//! Live camera smoke test. `--status` reports access without turning the camera on.

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn main() -> anyhow::Result<()> {
    use comilla_capture::{camera, CaptureSource, Pipeline};
    use std::time::Instant;

    if std::env::args().any(|a| a == "--status") {
        println!("{}", camera::status()?);
        return Ok(());
    }
    let seconds: f64 = std::env::args().nth(1).map_or(Ok(5.0), |s| s.parse())?;
    let mut pipeline = Pipeline::new(camera::Camera::start()?)?;
    let start = Instant::now();
    let (mut inputs, mut frames) = (0, 0);
    let mut state = None;
    while start.elapsed().as_secs_f64() < seconds {
        let Some(update) = pipeline.next_update()? else {
            break;
        };
        inputs += 1;
        frames += update.frames.len();
        if state != Some(update.state) {
            println!("{:.2}s face: {:?}", start.elapsed().as_secs_f64(), update.state);
            state = Some(update.state);
        }
    }
    println!(
        "input_frames={inputs} crops_25fps={frames} seconds={:.2}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
fn main() {
    eprintln!("camera capture is implemented for macOS, Windows and Linux only");
    std::process::exit(1);
}
