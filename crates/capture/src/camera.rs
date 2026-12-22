//! AVFoundation camera as a [`FrameSource`]. Video only; nothing is recorded or saved.
//! Settings follow `Sources/Comilla/Camera.swift`: 720p, full-range 4:2:0, unmirrored, no rotation,
//! late frames dropped.

use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2::rc::Retained;
use objc2::runtime::{Bool, ProtocolObject};
use objc2::{define_class, msg_send, AnyThread, DefinedClass};
use objc2_av_foundation::*;
use objc2_core_media::CMSampleBuffer;
use objc2_core_video::*;
use objc2_foundation::{NSDictionary, NSNumber, NSObject, NSObjectProtocol, NSString};

use crate::image::{Color, Image};
use crate::FrameSource;

struct Ivars {
    frames: SyncSender<(f64, Image)>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "ComillaCaptureDelegate"]
    #[ivars = Ivars]
    struct Delegate;

    unsafe impl NSObjectProtocol for Delegate {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for Delegate {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        fn output(&self, _output: &AVCaptureOutput, sample: &CMSampleBuffer, _: &AVCaptureConnection) {
            let time = unsafe { sample.presentation_time_stamp().seconds() };
            if let Some(buffer) = unsafe { sample.image_buffer() } {
                if let Some(image) = copy_nv12(&buffer) {
                    // A full channel means the consumer is busy: drop, so latency never builds up.
                    let _ = self.ivars().frames.try_send((time, image));
                }
            }
        }
    }
);

/// Copies a full-range bi-planar buffer out of the capture pool.
fn copy_nv12(buffer: &CVPixelBuffer) -> Option<Image> {
    if CVPixelBufferGetPixelFormatType(buffer) != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
        return None;
    }
    let flags = CVPixelBufferLockFlags::ReadOnly;
    if unsafe { CVPixelBufferLockBaseAddress(buffer, flags) } != 0 {
        return None;
    }
    let width = CVPixelBufferGetWidth(buffer);
    let height = CVPixelBufferGetHeight(buffer);
    let plane = |index: usize, row_bytes: usize, rows: usize| -> Option<Vec<u8>> {
        let base = CVPixelBufferGetBaseAddressOfPlane(buffer, index).cast::<u8>();
        let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, index);
        if base.is_null() || stride < row_bytes {
            return None;
        }
        let mut out = Vec::with_capacity(row_bytes * rows);
        for row in 0..rows {
            // Locked plane, `rows` rows of at least `row_bytes` bytes each.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(base.add(row * stride), row_bytes) });
        }
        Some(out)
    };
    let planes = plane(0, width, height).zip(plane(1, width.div_ceil(2) * 2, height.div_ceil(2)));
    unsafe { CVPixelBufferUnlockBaseAddress(buffer, flags) };
    planes.map(|(luma, chroma)| Image::new(width, height, luma, Color::CbCr(chroma)))
}

/// Authorization and default device, without turning the camera on.
pub fn status() -> Result<String> {
    let media = unsafe { AVMediaTypeVideo }.context("no video media type")?;
    let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) };
    let access = match status {
        AVAuthorizationStatus::Authorized => "authorized",
        AVAuthorizationStatus::Denied => "denied",
        AVAuthorizationStatus::Restricted => "restricted",
        _ => "not determined",
    };
    let device = unsafe { AVCaptureDevice::defaultDeviceWithMediaType(media) }
        .map(|d| unsafe { d.localizedName() }.to_string());
    Ok(format!(
        "access: {access}\ndevice: {}",
        device.as_deref().unwrap_or("none")
    ))
}

fn request_access() -> Result<()> {
    let media = unsafe { AVMediaTypeVideo }.context("no video media type")?;
    match unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) } {
        AVAuthorizationStatus::Authorized => Ok(()),
        AVAuthorizationStatus::NotDetermined => {
            let (tx, rx) = sync_channel(1);
            let handler = RcBlock::new(move |granted: Bool| {
                let _ = tx.send(granted.as_bool());
            });
            unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &handler) };
            ensure!(rx.recv_timeout(Duration::from_secs(60))?, "camera access denied");
            Ok(())
        }
        _ => bail!("camera access denied"),
    }
}

/// A running capture session. Dropping it turns the camera off.
pub struct Camera {
    session: Retained<AVCaptureSession>,
    output: Retained<AVCaptureVideoDataOutput>,
    frames: Receiver<(f64, Image)>,
    _delegate: Retained<Delegate>,
    queue: DispatchRetained<DispatchQueue>,
}

impl Camera {
    pub fn start() -> Result<Self> {
        request_access()?;
        let (tx, frames) = sync_channel(1);
        let delegate = Delegate::alloc().set_ivars(Ivars { frames: tx });
        let delegate: Retained<Delegate> = unsafe { msg_send![super(delegate), init] };
        let queue = DispatchQueue::new("comilla.capture.frames", None);

        unsafe {
            let media = AVMediaTypeVideo.context("no video media type")?;
            let device = AVCaptureDevice::defaultDeviceWithMediaType(media).context("no camera")?;
            let input = AVCaptureDeviceInput::deviceInputWithDevice_error(&device)
                .map_err(|e| anyhow!("camera input: {e}"))?;
            let session = AVCaptureSession::new();
            let output = AVCaptureVideoDataOutput::new();

            session.beginConfiguration();
            let preset = AVCaptureSessionPreset1280x720;
            session.setSessionPreset(if session.canSetSessionPreset(preset) {
                preset
            } else {
                AVCaptureSessionPresetHigh
            });
            let added = session.canAddInput(&input) && session.canAddOutput(&output);
            if added {
                session.addInput(&input);
                output.setAlwaysDiscardsLateVideoFrames(true);
                let format = NSNumber::new_u32(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
                // CFString and NSString are toll-free bridged.
                let key: &NSString = &*(kCVPixelBufferPixelFormatTypeKey as *const _ as *const NSString);
                let settings = NSDictionary::from_slices(&[key], &[&*format]);
                output.setVideoSettings(Some(settings.cast_unchecked()));
                output
                    .setSampleBufferDelegate_queue(Some(ProtocolObject::from_ref(&*delegate)), Some(&queue));
                session.addOutput(&output);
                if let Some(connection) = output.connectionWithMediaType(media) {
                    if connection.isVideoMirroringSupported() {
                        connection.setAutomaticallyAdjustsVideoMirroring(false);
                        connection.setVideoMirrored(false);
                    }
                    if connection.isVideoRotationAngleSupported(0.0) {
                        connection.setVideoRotationAngle(0.0);
                    }
                }
            }
            session.commitConfiguration();
            ensure!(added, "cannot configure the camera session");
            session.startRunning();
            ensure!(session.isRunning(), "camera did not start");
            Ok(Self {
                session,
                output,
                frames,
                _delegate: delegate,
                queue,
            })
        }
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

impl Drop for Camera {
    fn drop(&mut self) {
        unsafe {
            self.output.setSampleBufferDelegate_queue(None, None);
            self.session.stopRunning();
        }
        // Wait for the callback in progress, if any.
        self.queue.exec_sync(|| {});
    }
}
