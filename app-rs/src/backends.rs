//! Trait boundaries for capture, recognition, and text insertion.
//!
//! The real implementations are in `crate::real`, over `crates/capture`, `crates/decode` and
//! `crates/insert`. The deterministic stubs here keep every UI surface and state transition
//! drivable without camera, model weights or Accessibility (`COMILLA_BACKEND=stub`).

use comilla_capture::MouthFrame;

use crate::models::{DownloadStage, ModelFailure};
use crate::store::{Language, PhraseList};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraAccess {
    Authorized,
    NotDetermined,
    Denied,
    Restricted,
}

/// What the camera produced since the previous poll.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MouthFrameMeta {
    pub seq: u64,
    pub face_visible: bool,
    /// No face for more than a moment, or none yet: there is no picture to show.
    pub tracking_lost: bool,
    /// 25 fps mouth crops. Empty from the stubs.
    pub frames: Vec<MouthFrame>,
    /// The capture failed; no more frames will arrive.
    pub error: Option<String>,
    /// A recording reached its end. Cameras never set this.
    pub ended: bool,
}

/// The mouth crop the model reads, for the user to frame their face by. It stays in memory:
/// never written to disk or sent anywhere.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    /// Mirrored, 4 bytes per pixel, as `gpui::RenderImage` expects.
    pub bgra: Vec<u8>,
}

/// The end of a dictation, which a real model produces off the UI thread. The text is what
/// [`Recognizer::take_readings`] has not handed out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transcript {
    Pending,
    Ready(Result<String, ReadFailure>),
}

/// Why a dictation ended without words, mirroring `Recognizer.Failure` in
/// `Sources/Comilla/Recognizer.swift`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadFailure {
    /// No utterance was ever read: still lips, or no face in view.
    NoMotion,
    /// Reads ran but produced no words.
    NoWords,
    /// Phrase mode matched no saved phrase.
    NoMatch,
    /// An utterance exceeded the model's frame limit.
    TooLong,
    /// The engine failed; carries the message to show.
    Engine(String),
}

impl ReadFailure {
    /// The problem text, matching the `catch` mapping in
    /// `Sources/Comilla/Dictation.swift`. `saw_frame` stands in for Swift's
    /// `lastPreview.isFinite`: a face was seen but the lips never moved.
    pub fn message(&self, saw_frame: bool) -> String {
        match self {
            Self::NoMotion => {
                if saw_frame {
                    "No lip movement".into()
                } else {
                    "Face not visible".into()
                }
            }
            Self::NoWords => "No words recognized".into(),
            Self::NoMatch => "No clear phrase match".into(),
            Self::TooLong => "Try a shorter phrase".into(),
            Self::Engine(message) => message.clone(),
        }
    }
}

/// One read of an utterance, from its start. A final reading ends it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reading {
    pub text: String,
    pub is_final: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecognitionStep {
    /// The words of the utterance still being spoken.
    pub draft: String,
    pub done: bool,
}

// The stub only reports success outside tests; real inserters return the rest.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertOutcome {
    Inserted,
    NoAccess,
    NoField,
    Rejected,
}

pub trait CaptureSource {
    fn access_status(&self) -> CameraAccess;
    fn request_access(&mut self) -> CameraAccess;
    fn start(&mut self) -> Result<(), String>;
    fn stop(&mut self);
    fn next_frame(&mut self) -> Option<MouthFrameMeta>;
    /// The newest preview picture since the last call. The stubs have none.
    fn preview_frame(&mut self) -> Option<PreviewFrame> {
        None
    }
}

pub trait Recognizer {
    fn prepare(&mut self, language: Language, phrases: &PhraseList) -> Result<(), String>;
    fn start_stream(&mut self, language: Language, phrases: &PhraseList) -> Result<(), String>;
    /// Never blocks. Returns the newest draft, if there is one.
    fn feed_frame(&mut self, frame: &MouthFrameMeta) -> Option<RecognitionStep>;
    /// The readings made since the last call, in spoken order. Never blocks.
    fn take_readings(&mut self) -> Vec<Reading> {
        Vec::new()
    }
    fn finish(&mut self) -> Transcript;
    /// Polled after `finish` returned [`Transcript::Pending`].
    fn poll_transcript(&mut self) -> Transcript {
        Transcript::Pending
    }
    /// Discards the current stream.
    fn cancel(&mut self) {}
    /// Per-token permille bonus for the next stream. Empty is a stock decode.
    fn set_decode_bonus(&mut self, _bonus: Vec<i32>) {}
}

/// The frontmost app outside Comilla. The name labels the HUD; the bundle
/// identifier is what history records as `destination_app`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrontmostApp {
    /// Process id, so the inserter can skip Comilla itself.
    pub pid: i32,
    /// Localized name, for the HUD only.
    pub name: Option<String>,
    /// Bundle identifier, for history. `None` where the platform has none.
    pub bundle_id: Option<String>,
}

pub trait TextInserter {
    fn has_access(&self) -> bool;
    fn frontmost_app(&self) -> Option<FrontmostApp>;
    /// Remembers the focused field, so later text goes there and nowhere else.
    /// False when there is no field to type into.
    fn begin(&mut self) -> bool {
        true
    }
    /// Forgets that field; the next insert uses whatever has focus then.
    fn release(&mut self) {}
    fn insert_text(&mut self, text: &str) -> InsertOutcome;
}

/// Stub capture source simulating a ready camera producing 88x88 mouth-crop frames.
#[derive(Debug, Clone)]
pub struct StubCaptureSource {
    pub access: CameraAccess,
    running: bool,
    seq: u64,
    pub fail_start: Option<String>,
    /// A picture for the preview, when a test needs the HUD feed.
    pub preview: Option<PreviewFrame>,
}

impl Default for StubCaptureSource {
    fn default() -> Self {
        Self {
            access: CameraAccess::Authorized,
            running: false,
            seq: 0,
            fail_start: None,
            preview: None,
        }
    }
}

impl CaptureSource for StubCaptureSource {
    fn access_status(&self) -> CameraAccess {
        self.access
    }

    fn request_access(&mut self) -> CameraAccess {
        if self.access == CameraAccess::NotDetermined {
            self.access = CameraAccess::Authorized;
        }
        self.access
    }

    fn start(&mut self) -> Result<(), String> {
        if let Some(err) = &self.fail_start {
            return Err(err.clone());
        }
        self.running = true;
        self.seq = 0;
        Ok(())
    }

    fn stop(&mut self) {
        self.running = false;
    }

    fn next_frame(&mut self) -> Option<MouthFrameMeta> {
        if !self.running {
            return None;
        }
        self.seq += 1;
        Some(MouthFrameMeta {
            seq: self.seq,
            face_visible: true,
            ..MouthFrameMeta::default()
        })
    }

    fn preview_frame(&mut self) -> Option<PreviewFrame> {
        self.preview.clone()
    }
}

/// Stub recognizer streaming realistic draft -> final utterances (English or Spanish).
#[derive(Debug, Clone, Default)]
pub struct StubRecognizer {
    language: Option<Language>,
    phrase_hint: Option<String>,
    ticks: u64,
}

impl StubRecognizer {
    fn sample_words(&self) -> (&'static [&'static str], &'static str) {
        match self.language.unwrap_or(Language::English) {
            Language::English => (
                &[
                    "Meet",
                    "Meet me",
                    "Meet me at the",
                    "Meet me at the coffee shop",
                    "Meet me at the coffee shop on fifth street",
                ],
                "Meet me at the coffee shop on fifth street tomorrow morning, okay?",
            ),
            Language::Spanish => (
                &[
                    "Nos",
                    "Nos vemos",
                    "Nos vemos mañana",
                    "Nos vemos mañana en el café",
                    "Nos vemos mañana en el café de siempre",
                ],
                "Nos vemos mañana en el café de siempre.",
            ),
        }
    }
}

impl Recognizer for StubRecognizer {
    fn prepare(&mut self, language: Language, phrases: &PhraseList) -> Result<(), String> {
        self.language = Some(language);
        self.phrase_hint = if phrases.enabled {
            phrases.lines.first().cloned()
        } else {
            None
        };
        Ok(())
    }

    fn start_stream(&mut self, language: Language, phrases: &PhraseList) -> Result<(), String> {
        self.language = Some(language);
        self.phrase_hint = if phrases.enabled {
            phrases.lines.first().cloned()
        } else {
            None
        };
        self.ticks = 0;
        Ok(())
    }

    fn feed_frame(&mut self, _frame: &MouthFrameMeta) -> Option<RecognitionStep> {
        self.ticks += 1;
        if let Some(phrase) = &self.phrase_hint {
            let words: Vec<&str> = phrase.split_whitespace().collect();
            let take = ((self.ticks as usize).min(words.len())).max(1);
            return Some(RecognitionStep {
                draft: words[..take].join(" "),
                done: false,
            });
        }
        let (drafts, _) = self.sample_words();
        let idx = ((self.ticks / 2) as usize).min(drafts.len() - 1);
        Some(RecognitionStep {
            draft: drafts[idx].to_string(),
            done: false,
        })
    }

    fn finish(&mut self) -> Transcript {
        if let Some(phrase) = self.phrase_hint.take() {
            return Transcript::Ready(Ok(phrase));
        }
        let (_, final_text) = self.sample_words();
        Transcript::Ready(Ok(final_text.to_string()))
    }
}

/// Stub text inserter that tracks Accessibility status and can simulate rejected/pending inserts.
#[derive(Debug, Clone)]
pub struct StubTextInserter {
    pub has_access: bool,
    pub destination: Option<String>,
    /// Stands in for the frontmost app's bundle identifier in history.
    pub bundle_id: Option<String>,
    /// Whether `begin` finds a field, like the real capture does.
    pub has_field: bool,
    pub next_outcome: InsertOutcome,
    pub inserted_history: Vec<String>,
}

impl Default for StubTextInserter {
    fn default() -> Self {
        Self {
            has_access: true,
            destination: Some("Notes".into()),
            bundle_id: Some("com.example.notes".into()),
            has_field: true,
            next_outcome: InsertOutcome::Inserted,
            inserted_history: Vec::new(),
        }
    }
}

impl TextInserter for StubTextInserter {
    fn has_access(&self) -> bool {
        self.has_access
    }

    fn frontmost_app(&self) -> Option<FrontmostApp> {
        self.destination.clone().map(|name| FrontmostApp {
            pid: 1,
            name: Some(name),
            bundle_id: self.bundle_id.clone(),
        })
    }

    fn begin(&mut self) -> bool {
        self.has_access && self.has_field
    }

    fn insert_text(&mut self, text: &str) -> InsertOutcome {
        if !self.has_access {
            return InsertOutcome::NoAccess;
        }
        match self.next_outcome {
            InsertOutcome::Inserted => {
                self.inserted_history.push(text.to_string());
                InsertOutcome::Inserted
            }
            other => other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadEvent {
    Progress { stage: DownloadStage, percent: u8 },
    Finished,
    Failed(ModelFailure),
}

/// Fetches, verifies and converts a model. Polled from the app loop.
pub trait ModelDownloader {
    fn start(&mut self);
    fn cancel(&mut self);
    fn poll(&mut self) -> Option<DownloadEvent>;
}

/// Walks through the Swift app's stages without any network access.
#[derive(Debug, Default)]
pub struct StubModelDownloader {
    tick: Option<u32>,
    /// Fails after the weights "download", for exercising the error states.
    pub failure: Option<ModelFailure>,
}

impl StubModelDownloader {
    /// `COMILLA_STUB_DOWNLOAD=checksum|unavailable|conversion` makes the stub fail.
    pub fn from_env() -> Self {
        let failure = match std::env::var("COMILLA_STUB_DOWNLOAD").as_deref() {
            Ok("checksum") => Some(ModelFailure::Checksum),
            Ok("unavailable") => Some(ModelFailure::Unavailable),
            Ok("conversion") => Some(ModelFailure::Conversion),
            _ => None,
        };
        Self {
            tick: None,
            failure,
        }
    }
}

impl ModelDownloader for StubModelDownloader {
    fn start(&mut self) {
        self.tick = Some(0);
    }

    fn cancel(&mut self) {
        self.tick = None;
    }

    fn poll(&mut self) -> Option<DownloadEvent> {
        // Weights are 95 of 100 units, as in `ModelFiles.swift`.
        const WEIGHT_TICKS: u32 = 19;
        const CHECKING_TICKS: u32 = 4;
        const PREPARING_TICKS: u32 = 6;
        let tick = self.tick? + 1;
        self.tick = Some(tick);
        let event = if tick <= WEIGHT_TICKS {
            DownloadEvent::Progress {
                stage: DownloadStage::Downloading,
                percent: (tick * 5) as u8,
            }
        } else if let Some(failure) = self.failure {
            DownloadEvent::Failed(failure)
        } else if tick <= WEIGHT_TICKS + CHECKING_TICKS {
            DownloadEvent::Progress {
                stage: DownloadStage::Checking,
                percent: 95,
            }
        } else if tick <= WEIGHT_TICKS + CHECKING_TICKS + PREPARING_TICKS {
            DownloadEvent::Progress {
                stage: DownloadStage::Preparing,
                percent: 100,
            }
        } else {
            DownloadEvent::Finished
        };
        if matches!(event, DownloadEvent::Finished | DownloadEvent::Failed(_)) {
            self.tick = None;
        }
        Some(event)
    }
}
