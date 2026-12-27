//! `CaptureSource` over `crates/capture`, pulled on a thread because it blocks per frame.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

use comilla_capture::{CaptureSource as FrameStream, FaceState, Pipeline, Update};
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
use comilla_capture::{FrameSource, Processor, camera::Camera};

use super::preview::{Preview, PreviewSlot};
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
use super::warm;
use crate::backends::{CameraAccess, CaptureSource, MouthFrameMeta, PreviewFrame};

/// Opens a stream on the capture thread, so the stream need not be `Send`.
type Open = dyn Fn() -> anyhow::Result<Box<dyn FrameStream>> + Send + Sync;

/// What a finished or running stream has produced, readable while the source is boxed.
#[derive(Clone, Default)]
pub struct Progress {
    crops: Arc<AtomicUsize>,
    ended: Arc<AtomicBool>,
}

impl Progress {
    pub fn crops(&self) -> usize {
        self.crops.load(Ordering::Relaxed)
    }

    pub fn ended(&self) -> bool {
        self.ended.load(Ordering::Relaxed)
    }
}

/// An update, and whether there is a preview picture as of it.
type Seen = Result<Option<(Update, bool)>, String>;

struct Running {
    updates: Receiver<Seen>,
    stop: Arc<AtomicBool>,
    preview: PreviewSlot,
    thread: JoinHandle<()>,
}

pub struct ThreadedCapture {
    open: Arc<Open>,
    access: fn() -> CameraAccess,
    request: fn(),
    running: Option<Running>,
    /// A stopped thread that may still hold the camera.
    stopping: Option<JoinHandle<()>>,
    progress: Progress,
    seq: u64,
    face_visible: bool,
    pictured: bool,
}

impl ThreadedCapture {
    pub fn new(open: Arc<Open>, access: fn() -> CameraAccess, request: fn()) -> Self {
        Self {
            open,
            access,
            request,
            running: None,
            stopping: None,
            progress: Progress::default(),
            seq: 0,
            face_visible: false,
            pictured: false,
        }
    }
}

impl CaptureSource for ThreadedCapture {
    fn access_status(&self) -> CameraAccess {
        (self.access)()
    }

    fn request_access(&mut self) -> CameraAccess {
        // The system prompt answers later; access is read again when the app is active.
        if self.access_status() == CameraAccess::NotDetermined {
            (self.request)();
        }
        self.access_status()
    }

    /// Returns at once. A stream that cannot open reports through `next_frame`.
    fn start(&mut self) -> Result<(), String> {
        self.stop();
        self.progress.crops.store(0, Ordering::Relaxed);
        self.progress.ended.store(false, Ordering::Relaxed);
        self.face_visible = false;
        self.pictured = false;
        let stop = Arc::new(AtomicBool::new(false));
        let (send, updates) = channel();
        let (open, stopped) = (self.open.clone(), stop.clone());
        let preview = PreviewSlot::default();
        let mut pictures = Preview::new(preview.clone());
        let previous = self.stopping.take();
        let thread = std::thread::Builder::new()
            .name("comilla-capture".into())
            .spawn(move || {
                // One capture session at a time: the last one must have let go.
                if let Some(previous) = previous {
                    let _ = previous.join();
                }
                if stopped.load(Ordering::Relaxed) {
                    return;
                }
                let started = Instant::now();
                let mut first_picture = true;
                let mut stream = match open() {
                    Ok(stream) => stream,
                    Err(err) => {
                        let _ = send.send(Err(format!("{err:#}")));
                        return;
                    }
                };
                // Dropping the stream on the way out turns the camera off.
                while !stopped.load(Ordering::Relaxed) {
                    let update = stream
                        .next_update()
                        .map(|update| {
                            update.map(|update| {
                                let pictured = pictures.observe(&update);
                                if pictured
                                    && !update.frames.is_empty()
                                    && std::mem::take(&mut first_picture)
                                {
                                    let ms = started.elapsed().as_millis();
                                    eprintln!("capture: first mouth crop after {ms} ms");
                                }
                                (update, pictured)
                            })
                        })
                        .map_err(|err| format!("{err:#}"));
                    let last = !matches!(update, Ok(Some(_)));
                    if send.send(update).is_err() || last {
                        break;
                    }
                }
            })
            .map_err(|err| format!("Could not start capture: {err}"))?;
        self.running = Some(Running {
            updates,
            stop,
            preview,
            thread,
        });
        Ok(())
    }

    fn stop(&mut self) {
        if let Some(running) = self.running.take() {
            running.stop.store(true, Ordering::Relaxed);
            self.stopping = Some(running.thread);
        }
    }

    fn preview_frame(&mut self) -> Option<PreviewFrame> {
        let slot = &self.running.as_ref()?.preview;
        slot.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    fn next_frame(&mut self) -> Option<MouthFrameMeta> {
        let running = self.running.as_ref()?;
        let mut meta = MouthFrameMeta::default();
        let mut news = false;
        loop {
            match running.updates.try_recv() {
                Ok(Ok(Some((update, pictured)))) => {
                    self.pictured = pictured;
                    self.face_visible = update.state == FaceState::Detected;
                    meta.frames.extend(update.frames);
                }
                Ok(Ok(None)) => {
                    meta.ended = true;
                    self.progress.ended.store(true, Ordering::Relaxed);
                }
                Ok(Err(err)) => {
                    eprintln!("capture: {err}");
                    meta.error = Some(format!("Camera: {err}"));
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
            news = true;
        }
        if !news {
            return None;
        }
        self.progress
            .crops
            .fetch_add(meta.frames.len(), Ordering::Relaxed);
        self.seq += 1;
        meta.seq = self.seq;
        meta.face_visible = self.face_visible;
        meta.tracking_lost = !self.pictured;
        Some(meta)
    }
}

impl Drop for ThreadedCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A recording, decoded by `ffmpeg` on PATH. For the `--transcribe` check.
pub fn file(video: PathBuf) -> (ThreadedCapture, Progress) {
    let source = ThreadedCapture::new(
        Arc::new(move || {
            let file = comilla_capture::video::VideoFile::open(&video)?;
            Ok(Box::new(Pipeline::new(file)?) as Box<dyn FrameStream>)
        }),
        || CameraAccess::Authorized,
        || {},
    );
    let progress = source.progress.clone();
    (source, progress)
}

/// The camera through the models that were loaded ahead. Dropping it turns the camera off and
/// loads the models for the next one.
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
struct Live {
    camera: Camera,
    processor: Processor,
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
impl FrameStream for Live {
    fn next_update(&mut self) -> anyhow::Result<Option<Update>> {
        match self.camera.next_frame()? {
            Some((time, image)) => self.processor.process(time, &image).map(Some),
            None => Ok(None),
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
impl Drop for Live {
    fn drop(&mut self) {
        warm::PROCESSOR.load();
    }
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
pub fn camera() -> ThreadedCapture {
    warm::PROCESSOR.load();
    ThreadedCapture::new(
        Arc::new(|| {
            // The camera first: if it cannot open, the loaded models are kept.
            let camera = Camera::start()?;
            let processor = warm::PROCESSOR.take()?;
            Ok(Box::new(Live { camera, processor }) as Box<dyn FrameStream>)
        }),
        camera_access,
        request_camera_access,
    )
}

#[cfg(target_os = "macos")]
fn camera_access() -> CameraAccess {
    // The crate reports access as the first line of its status text.
    let status = comilla_capture::camera::status().unwrap_or_default();
    match status.lines().next() {
        Some("access: authorized") => CameraAccess::Authorized,
        Some("access: denied") => CameraAccess::Denied,
        Some("access: restricted") => CameraAccess::Restricted,
        _ => CameraAccess::NotDetermined,
    }
}

/// Windows and Linux have no camera permission we can query. Report Authorized so
/// dictation can open the camera. A failed `Camera::start` still becomes
/// `MouthFrameMeta.error` / `Phase::Problem`. Denied would block even trying.
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn camera_access() -> CameraAccess {
    CameraAccess::Authorized
}

/// Shows the system prompt without waiting for the answer. The crate's own request blocks.
#[cfg(target_os = "macos")]
fn request_camera_access() {
    use objc2_av_foundation::{AVCaptureDevice, AVMediaTypeVideo};

    let Some(media) = (unsafe { AVMediaTypeVideo }) else {
        return;
    };
    let handler = block2::RcBlock::new(|_: objc2::runtime::Bool| {});
    unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &handler) };
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn request_camera_access() {}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use comilla_capture::MouthFrame;

    use super::*;

    struct Fake(Vec<anyhow::Result<Update>>);

    impl FrameStream for Fake {
        fn next_update(&mut self) -> anyhow::Result<Option<Update>> {
            self.0.pop().transpose()
        }
    }

    fn update(state: FaceState, frames: usize) -> Update {
        Update {
            timestamp: 0.0,
            state,
            frames: vec![
                MouthFrame {
                    gray: [0; 88 * 88],
                    openness: 0.0,
                    timestamp: 0.0,
                };
                frames
            ],
            crop: None,
            anchors: None,
        }
    }

    fn drain(source: &mut ThreadedCapture) -> (usize, bool, Option<String>) {
        let (mut frames, mut visible, mut error) = (0, false, None);
        for _ in 0..200 {
            if let Some(meta) = source.next_frame() {
                frames += meta.frames.len();
                visible = meta.face_visible;
                error = error.or(meta.error);
                if meta.ended || error.is_some() {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        (frames, visible, error)
    }

    fn source(open: Arc<Open>) -> ThreadedCapture {
        ThreadedCapture::new(open, || CameraAccess::Authorized, || {})
    }

    #[test]
    fn frames_and_face_state_cross_the_thread() {
        let mut source = source(Arc::new(|| {
            // Popped from the back.
            Ok(Box::new(Fake(vec![
                Ok(update(FaceState::Detected, 3)),
                Ok(update(FaceState::TrackingLost, 0)),
                Ok(update(FaceState::Detected, 2)),
            ])) as Box<dyn FrameStream>)
        }));
        source.start().unwrap();
        assert_eq!(drain(&mut source), (5, true, None));
        source.stop();
        assert_eq!(source.next_frame(), None);
    }

    #[test]
    fn the_picture_and_its_loss_cross_the_thread() {
        let mut source = source(Arc::new(|| {
            let lost = |timestamp| Update {
                timestamp,
                ..update(FaceState::TrackingLost, 0)
            };
            // Popped from the back.
            Ok(Box::new(Fake(vec![
                Ok(lost(1.0)),
                Ok(update(FaceState::Detected, 1)),
            ])) as Box<dyn FrameStream>)
        }));
        source.start().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let meta = source.next_frame().unwrap();
        assert!(meta.tracking_lost && !meta.face_visible);
        assert_eq!(source.preview_frame(), None);
    }

    #[test]
    fn a_restart_waits_for_the_camera_to_be_released() {
        struct Held(Arc<AtomicUsize>);
        impl FrameStream for Held {
            fn next_update(&mut self) -> anyhow::Result<Option<Update>> {
                std::thread::sleep(Duration::from_millis(30));
                Ok(Some(update(FaceState::Detected, 0)))
            }
        }
        impl Drop for Held {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let open_now = Arc::new(AtomicUsize::new(0));
        let count = open_now.clone();
        let mut source = source(Arc::new(move || {
            anyhow::ensure!(count.fetch_add(1, Ordering::SeqCst) == 0, "two sessions");
            Ok(Box::new(Held(count.clone())) as Box<dyn FrameStream>)
        }));
        for _ in 0..3 {
            source.start().unwrap();
            let meta = loop {
                if let Some(meta) = source.next_frame() {
                    break meta;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            assert_eq!(meta.error, None);
        }
    }

    #[test]
    fn a_stream_that_cannot_open_reports_why() {
        let mut source = source(Arc::new(|| Err(anyhow::anyhow!("no camera"))));
        source.start().unwrap();
        assert_eq!(drain(&mut source).2.as_deref(), Some("Camera: no camera"));
    }
}

#[cfg(all(test, target_os = "macos"))]
mod probe {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    #[ignore = "turns the camera on"]
    fn time_to_first_preview() {
        for run in 1..=5 {
            let mut source = camera();
            // The first click comes some time after launch.
            if run % 2 == 0 {
                warm::PROCESSOR.finish();
                warm::PROCESSOR.load();
                std::thread::sleep(Duration::from_secs(30));
            }
            let start = Instant::now();
            source.start().unwrap();
            let mut first = None;
            let mut previews = 0;
            while first.is_none_or(|at: Duration| start.elapsed() - at < Duration::from_secs(8))
                && start.elapsed() < Duration::from_secs(60)
            {
                std::thread::sleep(Duration::from_millis(40));
                if let Some(meta) = source.next_frame() {
                    assert_eq!(meta.error, None);
                }
                if source.preview_frame().is_some() {
                    previews += u32::from(first.is_some());
                    first.get_or_insert(start.elapsed());
                }
            }
            eprintln!(
                "run {run}: warm {}, first preview {first:?}, then {previews} previews in 8 s",
                run % 2 == 0
            );
            source.stop();
            if let Some(thread) = source.stopping.take() {
                let _ = thread.join();
            }
        }
        warm::PROCESSOR.finish();
    }
}
