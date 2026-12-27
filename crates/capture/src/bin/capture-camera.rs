//! Live camera smoke test. `--status` reports access without turning the camera on.
//! `--profile [seconds]` times each stage and compares 25 fps slot vs camera-rate crop cadence.

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn main() -> anyhow::Result<()> {
    use std::time::Instant;

    use comilla_capture::{camera, CaptureSource, Pipeline};

    let mut profile = false;
    let mut seconds = 5.0f64;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--status" => {
                println!("{}", camera::status()?);
                return Ok(());
            }
            "--profile" => profile = true,
            other => seconds = other.parse()?,
        }
    }

    if profile {
        return profile_camera(seconds);
    }

    let mut pipeline = Pipeline::new(camera::Camera::start()?)?;
    let start = Instant::now();
    let (mut inputs, mut frames, mut slots, mut crops) = (0, 0, 0, 0);
    let mut state = None;
    while start.elapsed().as_secs_f64() < seconds {
        let Some(update) = pipeline.next_update()? else {
            break;
        };
        inputs += 1;
        frames += update.frames.len();
        slots += usize::from(!update.frames.is_empty());
        crops += usize::from(update.crop.is_some());
        if state != Some(update.state) {
            println!(
                "{:.2}s face: {:?}",
                start.elapsed().as_secs_f64(),
                update.state
            );
            state = Some(update.state);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "input_frames={inputs} crops_25fps={frames} preview_slot_updates={slots} camera_crops={crops} seconds={elapsed:.2}"
    );
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn profile_camera(seconds: f64) -> anyhow::Result<()> {
    use std::time::Instant;

    use comilla_capture::{camera, FrameSource, Processor, StageTimes};

    let mut camera = camera::Camera::start()?;
    let mut processor = Processor::new()?;
    let start = Instant::now();
    let mut waits = Vec::new();
    let mut processes = Vec::new();
    let mut stages: Vec<StageTimes> = Vec::new();
    let mut bgra = Vec::new();
    let (mut inputs, mut frames, mut slots, mut crops) = (0usize, 0usize, 0usize, 0usize);

    while start.elapsed().as_secs_f64() < seconds {
        let waited = Instant::now();
        let Some((time, image)) = camera.next_frame()? else {
            break;
        };
        waits.push(waited.elapsed().as_secs_f64() * 1000.0);
        let worked = Instant::now();
        let update = processor.process(time, &image)?;
        processes.push(worked.elapsed().as_secs_f64() * 1000.0);
        stages.push(processor.last_times());
        if let Some(gray) = &update.crop {
            let painted = Instant::now();
            let _ = gray
                .chunks(88)
                .flat_map(|row| row.iter().rev())
                .flat_map(|&v| [v, v, v, 255u8])
                .collect::<Vec<_>>();
            bgra.push(painted.elapsed().as_secs_f64() * 1000.0);
        }
        inputs += 1;
        frames += update.frames.len();
        slots += usize::from(!update.frames.is_empty());
        crops += usize::from(update.crop.is_some());
    }

    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
    let load = load_avg();
    println!("seconds={elapsed:.2} load={load} inputs={inputs}");
    print_stats("camera_wait_ms", &waits);
    print_stats("process_ms", &processes);
    print_stats(
        "faces_ms",
        &stages
            .iter()
            .map(|s| s.faces_us as f64 / 1000.0)
            .collect::<Vec<_>>(),
    );
    print_stats(
        "mesh_ms",
        &stages
            .iter()
            .map(|s| s.mesh_us as f64 / 1000.0)
            .collect::<Vec<_>>(),
    );
    print_stats(
        "mesh_sample_ms",
        &stages
            .iter()
            .map(|s| s.mesh_sample_us as f64 / 1000.0)
            .collect::<Vec<_>>(),
    );
    print_stats(
        "mesh_infer_ms",
        &stages
            .iter()
            .map(|s| s.mesh_infer_us as f64 / 1000.0)
            .collect::<Vec<_>>(),
    );
    print_stats(
        "crop_ms",
        &stages
            .iter()
            .map(|s| s.crop_us as f64 / 1000.0)
            .collect::<Vec<_>>(),
    );
    print_stats(
        "resample_ms",
        &stages
            .iter()
            .map(|s| s.resample_us as f64 / 1000.0)
            .collect::<Vec<_>>(),
    );
    print_stats("gray_to_bgra_ms", &bgra);
    println!(
        "input_fps={:.2} slot_preview_fps={:.2} crop_preview_fps={:.2} crops_25fps={} crops_25fps_rate={:.2}",
        inputs as f64 / elapsed,
        slots as f64 / elapsed,
        crops as f64 / elapsed,
        frames,
        frames as f64 / elapsed
    );
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn print_stats(name: &str, xs: &[f64]) {
    if xs.is_empty() {
        println!("{name} n=0");
        return;
    }
    let (mean, p50, p95) = summarize(xs);
    println!("{name} n={} mean={mean:.3} p50={p50:.3} p95={p95:.3}", xs.len());
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn summarize(xs: &[f64]) -> (f64, f64, f64) {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let p50 = v[v.len() / 2];
    let p95 = v[((v.len() * 95) / 100).min(v.len() - 1)];
    (mean, p50, p95)
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn load_avg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().map(str::to_string))
        .unwrap_or_else(|| {
            std::process::Command::new("sysctl")
                .args(["-n", "vm.loadavg"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "?".into())
        })
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
fn main() {
    eprintln!("camera capture is implemented for macOS, Windows and Linux only");
    std::process::exit(1);
}
