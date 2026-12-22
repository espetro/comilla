//! Trait boundaries for capture, recognition, and text insertion.
//!
//! Real implementations arrive from sibling workers (`crates/capture`, `crates/insert`) and M1
//! (ONNX Runtime decoder). The shell ships deterministic stub/mock backends so every UI surface
//! and state transition is drivable end-to-end without camera, model weights, or Accessibility.

use crate::store::{Language, PhraseList};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraAccess {
    Authorized,
    NotDetermined,
    Denied,
    Restricted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MouthFrameMeta {
    pub seq: u64,
    pub face_visible: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecognitionStep {
    pub draft: String,
    pub final_chunk: Option<String>,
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
}

pub trait Recognizer {
    fn prepare(&mut self, language: Language, phrases: &PhraseList) -> Result<(), String>;
    fn start_stream(&mut self, language: Language, phrases: &PhraseList);
    fn feed_frame(&mut self, frame: &MouthFrameMeta) -> Option<RecognitionStep>;
    fn finish(&mut self) -> Option<String>;
}

pub trait TextInserter {
    fn has_access(&self) -> bool;
    fn frontmost_app_name(&self) -> Option<String>;
    fn insert_text(&mut self, text: &str) -> InsertOutcome;
}

/// Stub capture source simulating a ready camera producing 88x88 mouth-crop frames.
#[derive(Debug, Clone)]
pub struct StubCaptureSource {
    pub access: CameraAccess,
    running: bool,
    seq: u64,
    pub fail_start: Option<String>,
}

impl Default for StubCaptureSource {
    fn default() -> Self {
        Self {
            access: CameraAccess::Authorized,
            running: false,
            seq: 0,
            fail_start: None,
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
        })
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

    fn start_stream(&mut self, language: Language, phrases: &PhraseList) {
        self.language = Some(language);
        self.phrase_hint = if phrases.enabled {
            phrases.lines.first().cloned()
        } else {
            None
        };
        self.ticks = 0;
    }

    fn feed_frame(&mut self, _frame: &MouthFrameMeta) -> Option<RecognitionStep> {
        self.ticks += 1;
        if let Some(phrase) = &self.phrase_hint {
            let words: Vec<&str> = phrase.split_whitespace().collect();
            let take = ((self.ticks as usize).min(words.len())).max(1);
            return Some(RecognitionStep {
                draft: words[..take].join(" "),
                final_chunk: None,
                done: false,
            });
        }
        let (drafts, _) = self.sample_words();
        let idx = ((self.ticks / 2) as usize).min(drafts.len() - 1);
        Some(RecognitionStep {
            draft: drafts[idx].to_string(),
            final_chunk: None,
            done: false,
        })
    }

    fn finish(&mut self) -> Option<String> {
        if let Some(phrase) = self.phrase_hint.take() {
            return Some(phrase);
        }
        let (_, final_text) = self.sample_words();
        Some(final_text.to_string())
    }
}

/// Stub text inserter that tracks Accessibility status and can simulate rejected/pending inserts.
#[derive(Debug, Clone)]
pub struct StubTextInserter {
    pub has_access: bool,
    pub destination: Option<String>,
    pub next_outcome: InsertOutcome,
    pub inserted_history: Vec<String>,
}

impl Default for StubTextInserter {
    fn default() -> Self {
        Self {
            has_access: true,
            destination: Some("Notes".into()),
            next_outcome: InsertOutcome::Inserted,
            inserted_history: Vec::new(),
        }
    }
}

impl TextInserter for StubTextInserter {
    fn has_access(&self) -> bool {
        self.has_access
    }

    fn frontmost_app_name(&self) -> Option<String> {
        self.destination.clone()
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
