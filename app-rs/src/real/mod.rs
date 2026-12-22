//! The real backends: `crates/capture`, `crates/decode` and `crates/insert` behind the shell's
//! traits. Camera and model run on their own threads so the UI never blocks on them.
//!
//! The ONNX weights are research-only derivatives and must not ship.

mod capture;
mod inserter;
mod preview;
mod recognizer;
mod segment;
mod warm;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::models::{ModelFiles, OnnxModels};
use crate::state::{DictationState, Phase};
use crate::store::{Language, LocalStore};

/// The dictation state over the camera, the ONNX model and the accessibility API.
#[cfg(target_os = "macos")]
pub fn state(store: LocalStore, models: OnnxModels) -> DictationState {
    DictationState::with_backends(
        store,
        Box::new(capture::camera()),
        Box::new(recognizer::onnx(models)),
        Box::new(inserter::mac()),
    )
}

/// Camera (nokhwa) + ONNX + UIA.
#[cfg(target_os = "windows")]
pub fn state(store: LocalStore, models: OnnxModels) -> DictationState {
    DictationState::with_backends(
        store,
        Box::new(capture::camera()),
        Box::new(recognizer::onnx(models)),
        Box::new(inserter::windows()),
    )
}

/// Camera (nokhwa over V4L2) + ONNX + AT-SPI.
#[cfg(target_os = "linux")]
pub fn state(store: LocalStore, models: OnnxModels) -> DictationState {
    DictationState::with_backends(
        store,
        Box::new(capture::camera()),
        Box::new(recognizer::onnx(models)),
        Box::new(inserter::linux()),
    )
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
pub fn state(store: LocalStore, _: OnnxModels) -> DictationState {
    DictationState::new(store)
}

/// Feeds a recording through the same state machine, capture and model code as a dictation.
/// Only the text field is a stand-in: the words are printed. Returns the exit code.
pub fn transcribe(video: PathBuf) -> i32 {
    let models = OnnxModels::load_default();
    if let Err(err) = models.check() {
        eprintln!("{err}");
        return 1;
    }
    let mut store = LocalStore::in_memory();
    store.data.completed_setup = true;
    store.data.language = Language::English;
    let started = Instant::now();
    let (capture, progress) = capture::file(video);
    let mut state = DictationState::with_backends(
        store,
        Box::new(capture),
        Box::new(recognizer::onnx(models.clone())),
        Box::new(crate::backends::StubTextInserter::default()),
    )
    .with_models(
        ModelFiles::onnx(models),
        Box::new(crate::backends::StubModelDownloader::default()),
    );
    state.watchdog = false;
    state.toggle();
    let mut captured = None;
    while state.phase == Phase::Recording {
        std::thread::sleep(Duration::from_millis(20));
        state.tick();
        if progress.ended() {
            captured = Some(started.elapsed().as_secs_f64());
            state.stop();
        }
    }
    while state.phase == Phase::Reading {
        std::thread::sleep(Duration::from_millis(20));
        state.tick();
    }
    eprintln!(
        "crops={} captured={:.1}s total={:.1}s",
        progress.crops(),
        captured.unwrap_or_default(),
        started.elapsed().as_secs_f64()
    );
    match &state.phase {
        Phase::Inserted => {
            println!("{}", state.transcript);
            0
        }
        phase => {
            eprintln!("{phase:?}");
            1
        }
    }
}

/// The state machine over all three adapters, with fake devices behind them.
#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use comilla_capture::{CaptureSource as FrameStream, FaceState, MouthFrame, Update};
    use comilla_insert::{AccessState, InsertFailure, InsertTarget, TextInserter};

    use super::capture::ThreadedCapture;
    use super::inserter::CapturedInserter;
    use super::recognizer::{Engine, ThreadedRecognizer};
    use super::segment::tests::frames;
    use super::*;
    use crate::backends::{CameraAccess, FrontmostApp};

    struct Camera {
        speech: Option<Vec<MouthFrame>>,
        /// The face leaves the picture after speaking, which ends the utterance.
        leaves: bool,
    }

    impl FrameStream for Camera {
        fn next_update(&mut self) -> anyhow::Result<Option<Update>> {
            // One burst of speech, then no new crops until stopped.
            let speech = self.speech.take();
            if speech.is_none() {
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(Some(Update {
                timestamp: 0.0,
                state: if speech.is_none() && self.leaves {
                    FaceState::None
                } else {
                    FaceState::Detected
                },
                frames: speech.unwrap_or_default(),
                crop: None,
                anchors: None,
            }))
        }
    }

    struct Model;

    impl Engine for Model {
        fn draft(&mut self, _: &[MouthFrame]) -> Result<String, String> {
            Ok("HELLO".into())
        }

        fn read(&mut self, _: &[MouthFrame]) -> Result<String, String> {
            Ok("HELLO THERE".into())
        }

        fn match_phrase(
            &mut self,
            _: &[MouthFrame],
            _: &[String],
        ) -> Result<Option<usize>, String> {
            Ok(None)
        }
    }

    const SENTENCE: &str = "HELLO THERE MY OLD FRIEND HOW";

    /// Hears one more word of the sentence with every ten frames.
    struct Growing(Arc<AtomicUsize>);

    impl Engine for Growing {
        fn draft(&mut self, frames: &[MouthFrame]) -> Result<String, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let words: Vec<&str> = SENTENCE.split(' ').take(frames.len() / 10).collect();
            Ok(words.join(" "))
        }

        fn read(&mut self, _: &[MouthFrame]) -> Result<String, String> {
            Ok(SENTENCE.into())
        }

        fn match_phrase(
            &mut self,
            _: &[MouthFrame],
            _: &[String],
        ) -> Result<Option<usize>, String> {
            Ok(None)
        }
    }

    /// Speaks on without a pause, sending more frames only once the last ones were read.
    struct Talker {
        bursts: VecDeque<Vec<MouthFrame>>,
        sent: usize,
        reads: Arc<AtomicUsize>,
    }

    impl FrameStream for Talker {
        fn next_update(&mut self) -> anyhow::Result<Option<Update>> {
            let mut speech = None;
            if self.reads.load(Ordering::SeqCst) >= self.sent {
                speech = self.bursts.pop_front();
                self.sent += usize::from(speech.is_some());
            }
            if speech.is_none() {
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(Some(Update {
                timestamp: 0.0,
                state: FaceState::Detected,
                frames: speech.unwrap_or_default(),
                crop: None,
                anchors: None,
            }))
        }
    }

    #[derive(Clone, Default)]
    struct Field(Rc<RefCell<String>>);

    impl InsertTarget for Field {
        fn insert(&mut self, text: &str) -> comilla_insert::InsertOutcome {
            let mut field = self.0.borrow_mut();
            if !field.is_empty() {
                field.push(' ');
            }
            field.push_str(text);
            comilla_insert::InsertOutcome::Inserted
        }
    }

    impl TextInserter for Field {
        type Target = Field;

        fn access(&self) -> AccessState {
            AccessState::Granted
        }

        fn capture(&self) -> Result<Field, InsertFailure> {
            Ok(self.clone())
        }

        fn capture_in_pid(&self, _: i32) -> Result<Field, InsertFailure> {
            Ok(self.clone())
        }
    }

    fn dictation(field: Field, camera_opens: bool) -> DictationState {
        dictation_with(field, camera_opens, false)
    }

    fn dictation_with(field: Field, camera_opens: bool, leaves: bool) -> DictationState {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let capture = ThreadedCapture::new(
            Arc::new(move || {
                anyhow::ensure!(camera_opens, "no camera");
                Ok(Box::new(Camera {
                    speech: Some(frames(0, 40, true)),
                    leaves,
                }) as Box<dyn FrameStream>)
            }),
            || CameraAccess::Authorized,
            || {},
        );
        DictationState::with_backends(
            store,
            Box::new(capture),
            Box::new(ThreadedRecognizer::new(
                Box::new(|| Ok(())),
                Arc::new(|| Ok(Box::new(Model) as Box<dyn Engine>)),
            )),
            Box::new(CapturedInserter::new(field, || {
                Some(FrontmostApp {
                    pid: 1,
                    name: None,
                    bundle_id: None,
                })
            })),
        )
    }

    fn tick_until(state: &mut DictationState, done: impl Fn(&DictationState) -> bool) {
        for _ in 0..400 {
            state.tick();
            if done(state) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("stuck in {:?}", state.phase);
    }

    #[test]
    fn dictation_reaches_the_field() {
        let field = Field::default();
        let mut state = dictation(field.clone(), true);
        state.toggle();
        tick_until(&mut state, |s| !s.draft.is_empty());
        state.toggle();
        assert_eq!(state.phase, Phase::Reading);
        tick_until(&mut state, |s| s.phase == Phase::Inserted);
        assert_eq!(*field.0.borrow(), "Hello there");
    }

    #[test]
    fn a_finished_utterance_is_typed_while_still_recording() {
        let field = Field::default();
        let mut state = dictation_with(field.clone(), true, true);
        state.toggle();
        tick_until(&mut state, |s| !s.transcript.is_empty());
        assert_eq!(state.phase, Phase::Recording);
        assert_eq!(*field.0.borrow(), "Hello there");

        state.stop();
        tick_until(&mut state, |s| s.phase == Phase::Inserted);
        assert_eq!(*field.0.borrow(), "Hello there");
    }

    #[test]
    fn words_are_typed_while_the_utterance_goes_on() {
        let field = Field::default();
        let reads = Arc::new(AtomicUsize::new(0));
        let counter = reads.clone();
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let capture = ThreadedCapture::new(
            Arc::new(move || {
                let mut speech = frames(0, 60, true);
                let rest = speech.split_off(20);
                let mut bursts = VecDeque::from([speech]);
                bursts.extend(rest.chunks(10).map(<[MouthFrame]>::to_vec));
                Ok(Box::new(Talker {
                    bursts,
                    sent: 0,
                    reads: counter.clone(),
                }) as Box<dyn FrameStream>)
            }),
            || CameraAccess::Authorized,
            || {},
        );
        let mut state = DictationState::with_backends(
            store,
            Box::new(capture),
            Box::new(ThreadedRecognizer::new(
                Box::new(|| Ok(())),
                Arc::new(move || Ok(Box::new(Growing(reads.clone())) as Box<dyn Engine>)),
            )),
            Box::new(CapturedInserter::new(field.clone(), || {
                Some(FrontmostApp {
                    pid: 1,
                    name: None,
                    bundle_id: None,
                })
            })),
        );

        state.toggle();
        // The fifth reading, of 60 frames, confirms the fourth word.
        tick_until(&mut state, |s| s.transcript == "Hello there my old");
        assert_eq!(state.phase, Phase::Recording);
        assert_eq!(*field.0.borrow(), "Hello there my old");

        state.stop();
        tick_until(&mut state, |s| s.phase == Phase::Inserted);
        assert_eq!(*field.0.borrow(), "Hello there my old friend how");
    }

    #[test]
    fn cancelling_while_reading_inserts_nothing() {
        let field = Field::default();
        let mut state = dictation(field.clone(), true);
        state.toggle();
        tick_until(&mut state, |s| !s.draft.is_empty());
        state.stop();
        state.cancel();
        state.tick();
        assert_eq!(state.phase, Phase::Idle);
        assert!(field.0.borrow().is_empty());
    }

    #[test]
    fn a_camera_failure_is_shown() {
        let mut state = dictation(Field::default(), false);
        state.toggle();
        tick_until(&mut state, |s| {
            s.phase == Phase::Problem("Camera: no camera".into())
        });
    }
}
