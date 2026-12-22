//! nokhwa camera as a [`FrameSource`] on Windows (Media Foundation) and Linux (V4L2).
//! Mirrors `camera.rs` on macOS: roughly 720p, unmirrored, a bounded channel that drops
//! late frames, and a clean shutdown on drop. Timestamps are the capture timestamp when
//! the backend provides one, else seconds since the stream opened.

use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use nokhwa::utils::{ApiBackend, CameraFormat, CameraIndex, CameraInfo, FrameFormat, RequestedFormat, RequestedFormatType};
use nokhwa::{query, CallbackCamera, Camera as Device};
use nokhwa::pixel_format::RgbFormat;

use crate::camera_fmt::{choose_format, FormatCandidate};
use crate::image::Image;
use crate::FrameSource;

/// Formats `RgbFormat` can decode into RGB24 with `decoding` disabled: the
/// uncompressed ones plus `BGR`. `GRAY` is excluded (the landmark path needs
/// color) and `MJPEG` too, since it needs the `mjpeg` feature we left off.
fn decodable(format: FrameFormat) -> bool {
    !matches!(format, FrameFormat::GRAY | FrameFormat::MJPEG)
}

/// Lists cameras without opening a stream. Permission prompts, when the OS has them,
/// fire on stream open instead.
pub fn status() -> Result<String> {
    let cameras = query(ApiBackend::Auto).context("enumerate cameras")?;
    if cameras.is_empty() {
        return Ok("devices: none".to_string());
    }
    let lines = cameras
        .iter()
        .map(|info| format!("- {} ({})", info.human_name(), describe(info)))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(format!("devices:\n{lines}"))
}

fn describe(info: &CameraInfo) -> String {
    match info.index() {
        CameraIndex::Index(i) => format!("index {i}"),
        other => format!("{other:?}"),
    }
}

/// First camera from the platform query, or index 0 when the query cannot run.
fn default_index() -> CameraIndex {
    query(ApiBackend::Auto)
        .ok()
        .and_then(|cameras| cameras.first().map(|info| info.index().clone()))
        .unwrap_or(CameraIndex::Index(0))
}

/// Picks the format closest to the 720p contract among decodable ones.
fn pick_format(camera: &mut Device) -> Result<CameraFormat> {
    let formats = camera.compatible_camera_formats().context("list camera formats")?;
    let mut candidates: Vec<FormatCandidate> = Vec::new();
    let mut decodable_formats = Vec::new();
    for format in formats {
        if decodable(format.format()) {
            let resolution = format.resolution();
            candidates.push((resolution.width(), resolution.height(), format.frame_rate()));
            decodable_formats.push(format);
        }
    }
    let index = choose_format(&candidates).context("no decodable camera format")?;
    Ok(decodable_formats[index])
}

/// Decode one captured buffer to RGB24 and push it, dropping when the consumer is busy.
fn push_frame(
    tx: &SyncSender<(f64, Image)>,
    buffer: &nokhwa::Buffer,
    started: Instant,
) {
    let time = buffer
        .capture_timestamp()
        .map(|d| d.as_secs_f64())
        .unwrap_or_else(|| started.elapsed().as_secs_f64());
    let Ok(image) = buffer.decode_image::<RgbFormat>() else {
        return;
    };
    let image = Image::from_rgb(
        image.width() as usize,
        image.height() as usize,
        image.into_raw(),
    );
    // A full channel means the consumer is busy: drop, so latency never builds up.
    let _ = tx.try_send((time, image));
}

/// A running capture stream. Dropping it turns the camera off.
pub struct Camera {
    frames: Receiver<(f64, Image)>,
    _camera: CallbackCamera,
}

impl Camera {
    pub fn start() -> Result<Self> {
        let mut device = Device::new(
            default_index(),
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::None),
        )
        .map_err(|e| anyhow!("open camera: {e}"))?;
        let format = pick_format(&mut device)?;
        device
            .set_camera_requset(RequestedFormat::new::<RgbFormat>(
                RequestedFormatType::Exact(format),
            ))
            .context("set camera format")?;

        let (tx, frames) = sync_channel(1);
        let started = Instant::now();
        let camera = CallbackCamera::with_custom(device, move |buffer| {
            push_frame(&tx, &buffer, started);
        });
        let mut camera = camera;
        camera.open_stream().map_err(|e| anyhow!("start camera stream: {e}"))?;
        ensure!(camera.is_stream_open().unwrap_or(false), "camera did not start");
        Ok(Self {
            frames,
            _camera: camera,
        })
    }
}

impl FrameSource for Camera {
    fn next_frame(&mut self) -> Result<Option<(f64, Image)>> {
        match self.frames.recv_timeout(Duration::from_secs(5)) {
            Ok(frame) => Ok(Some(frame)),
            Err(RecvTimeoutError::Timeout) => bail!("no camera frame for 5 s"),
            Err(RecvTimeoutError::Disconnected) => Ok(None),
        }
    }
}
