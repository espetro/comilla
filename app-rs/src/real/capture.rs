//! `CaptureSource` over `crates/capture`, pulled on a thread because it blocks per frame.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, PoisonError};
use std::thread::JoinHandle;

use comilla_capture::{CaptureSource as FrameStream, FaceState, Pipeline, Update};

use super::preview::PreviewSlot;
#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
use super::preview::Tap;
use crate::backends::{CameraAccess, CaptureSource, MouthFrameMeta, PreviewFrame};

/// Opens a stream on the capture thread, so the stream need not be `Send`. A camera stream
/// fills the preview slot.
type Open = dyn Fn(PreviewSlot) -> anyhow::Result<Box<dyn FrameStream>> + Send + Sync;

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

struct Running {
    updates: Receiver<Result<Option<Update>, String>>,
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
        let stop = Arc::new(AtomicBool::new(false));
        let (send, updates) = channel();
        let (open, stopped) = (self.open.clone(), stop.clone());
        let preview = PreviewSlot::default();
        let slot = preview.clone();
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
                let mut stream = match open(slot) {
                    Ok(stream) => stream,
                    Err(err) => {
                        let _ = send.send(Err(format!("{err:#}")));
                        return;
                    }
                };
                // Dropping the stream on the way out turns the camera off.
                while !stopped.load(Ordering::Relaxed) {
                    let update = stream.next_update().map_err(|err| format!("{err:#}"));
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
                Ok(Ok(Some(update))) => {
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
        Arc::new(move |_| {
            let file = comilla_capture::video::VideoFile::open(&video)?;
            Ok(Box::new(Pipeline::new(file)?) as Box<dyn FrameStream>)
        }),
        || CameraAccess::Authorized,
        || {},
    );
    let progress = source.progress.clone();
    (source, progress)
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
pub fn camera() -> ThreadedCapture {
    ThreadedCapture::new(
        Arc::new(|preview| {
            let camera = comilla_capture::camera::Camera::start()?;
            let tapped = Tap::new(camera, preview);
            Ok(Box::new(Pipeline::new(tapped)?) as Box<dyn FrameStream>)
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
        let mut source = source(Arc::new(|_| {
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
        let mut source = source(Arc::new(move |_| {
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
        let mut source = source(Arc::new(|_| Err(anyhow::anyhow!("no camera"))));
        source.start().unwrap();
        assert_eq!(drain(&mut source).2.as_deref(), Some("Camera: no camera"));
    }
}
