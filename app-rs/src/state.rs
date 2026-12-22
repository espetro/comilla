use crate::backends::{
    CameraAccess, CaptureSource, InsertOutcome, Recognizer, StubCaptureSource, StubRecognizer,
    StubTextInserter, TextInserter,
};
use crate::services::hotkeys::format_shortcut_label;
use crate::store::{Language, LocalStore, PhraseList, ShortcutPref};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Waiting,
    Starting,
    Recording,
    Reading,
    Inserted,
    Review,
    Problem(String),
}

impl Phase {
    pub fn is_active(&self) -> bool {
        matches!(self, Phase::Starting | Phase::Recording | Phase::Reading)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupStep {
    Camera,
    Typing,
    Repair,
    Practice,
}

impl SetupStep {
    pub fn first(camera: CameraAccess, typing: bool) -> Option<Self> {
        if camera != CameraAccess::Authorized {
            Some(Self::Camera)
        } else if !typing {
            Some(Self::Typing)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sheet {
    Phrases,
    Settings,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortcutStatus {
    pub pref: ShortcutPref,
    pub conflict: bool,
    pub error: Option<String>,
}

/// The one button that drives dictation, shared by the window, the tray menu and tests.
/// Mirrors `Dictation.primaryAction` in `Sources/Comilla/Dictation.swift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimaryAction {
    Cancel,
    Stop { preview: bool },
    Finishing,
    Insert,
    SetUpCamera,
    EnableTyping,
    Start,
}

impl PrimaryAction {
    pub fn title(self) -> &'static str {
        match self {
            Self::Cancel => "Cancel",
            Self::Stop { preview: true } => "Stop preview",
            Self::Stop { preview: false } => "Stop dictation",
            Self::Finishing => "Finishing…",
            Self::Insert => "Insert in a field…",
            Self::SetUpCamera => "Set up camera",
            Self::EnableTyping => "Enable direct typing",
            Self::Start => "Start dictation",
        }
    }
}

pub struct DictationState {
    pub store: LocalStore,
    pub phase: Phase,
    pub setup: Option<SetupStep>,
    pub sheet: Option<Sheet>,
    pub transcript: String,
    pub draft: String,
    pub pending: String,
    pub destination: Option<String>,
    pub preview_only: bool,
    pub has_preview_frame: bool,
    pub seconds: u32,
    pub camera_access: CameraAccess,
    pub has_access: bool,
    pub shortcuts: Vec<ShortcutStatus>,
    pub repair_checked: bool,
    /// Global shortcuts are released while Settings records a new one.
    pub capturing_shortcut: bool,
    pub capture: Box<dyn CaptureSource>,
    pub recognizer: Box<dyn Recognizer>,
    pub inserter: Box<dyn TextInserter>,
}

impl DictationState {
    pub fn new(store: LocalStore) -> Self {
        let capture = Box::new(StubCaptureSource::default());
        let recognizer = Box::new(StubRecognizer::default());
        let inserter = Box::new(StubTextInserter::default());
        Self::with_backends(store, capture, recognizer, inserter)
    }

    pub fn with_backends(
        store: LocalStore,
        capture: Box<dyn CaptureSource>,
        recognizer: Box<dyn Recognizer>,
        inserter: Box<dyn TextInserter>,
    ) -> Self {
        let camera_access = capture.access_status();
        let has_access = inserter.has_access();
        let shortcuts = store
            .data
            .shortcuts
            .iter()
            .cloned()
            .map(|mut pref| {
                pref.label = format_shortcut_label(&pref.spec);
                pref
            })
            .map(|pref| ShortcutStatus {
                pref,
                conflict: false,
                error: None,
            })
            .collect();
        let mut state = Self {
            store,
            phase: Phase::Idle,
            setup: None,
            sheet: None,
            transcript: String::new(),
            draft: String::new(),
            pending: String::new(),
            destination: None,
            preview_only: false,
            has_preview_frame: false,
            seconds: 0,
            camera_access,
            has_access,
            shortcuts,
            repair_checked: false,
            capturing_shortcut: false,
            capture,
            recognizer,
            inserter,
        };
        if !state.store.data.completed_setup {
            state.setup = SetupStep::first(state.camera_access, state.has_access);
        }
        let lang = state.language();
        let phrases = state.phrases();
        let _ = state.recognizer.prepare(lang, &phrases);
        state
    }

    pub fn language(&self) -> Language {
        self.store.data.language
    }

    pub fn set_language(&mut self, language: Language) {
        self.store.data.language = language;
        let phrases = self.phrases();
        let _ = self.recognizer.prepare(language, &phrases);
        let _ = self.store.save();
    }

    pub fn phrases(&self) -> PhraseList {
        self.store.data.phrases_for(self.language())
    }

    pub fn save_phrases(&mut self, list: PhraseList) {
        let lang = self.language();
        self.store.data.set_phrases(lang, list);
        let _ = self.store.save();
    }

    pub fn can_configure(&self) -> bool {
        self.setup.is_none() && !self.phase.is_active() && self.sheet.is_none()
    }

    pub fn camera_blocked(&self) -> bool {
        matches!(
            self.camera_access,
            CameraAccess::Denied | CameraAccess::Restricted
        )
    }

    pub fn active_shortcut_hint(&self) -> String {
        let labels: Vec<&str> = self
            .shortcuts
            .iter()
            .filter(|s| s.pref.enabled && !s.conflict)
            .map(|s| s.pref.label.as_str())
            .collect();
        if labels.is_empty() {
            String::new()
        } else {
            labels.join(" or ")
        }
    }

    pub fn active_shortcut_labels(&self) -> Vec<String> {
        self.shortcuts
            .iter()
            .filter(|s| s.pref.enabled && !s.conflict)
            .map(|s| s.pref.label.clone())
            .collect()
    }

    pub fn word_count(&self) -> usize {
        self.transcript.split_whitespace().count()
    }

    pub fn word_count_label(&self) -> String {
        let n = self.word_count();
        if n == 1 {
            "1 word".into()
        } else {
            format!("{n} words")
        }
    }

    pub fn has_result(&self) -> bool {
        !self.phase.is_active() && !self.transcript.is_empty()
    }

    pub fn status(&self) -> String {
        match &self.phase {
            Phase::Idle => "Type with your lips".into(),
            Phase::Waiting => "Choose a text field".into(),
            Phase::Starting => "Starting camera…".into(),
            Phase::Recording => {
                if !self.has_preview_frame {
                    "Face the camera".into()
                } else if self.preview_only {
                    "Preview".into()
                } else if let Some(dest) = &self.destination {
                    format!("Typing in {dest}")
                } else {
                    "Recording".into()
                }
            }
            Phase::Reading => "Finishing…".into(),
            Phase::Inserted => format!("Typed {}", self.word_count_label()),
            Phase::Review => "Ready to insert".into(),
            Phase::Problem(msg) => msg.clone(),
        }
    }

    pub fn hint(&self) -> String {
        if self.camera_access != CameraAccess::Authorized {
            return "Allow camera access to read your lips.".into();
        }
        match self.phase {
            Phase::Starting => return "Wait for the camera preview.".into(),
            Phase::Reading => return "The camera is off.".into(),
            Phase::Recording if !self.has_preview_frame => {
                return "Keep one face in view.".into();
            }
            Phase::Recording if self.phrases().enabled => {
                return "Pause after each saved phrase.".into();
            }
            Phase::Recording => {
                return "Mouth a short sentence at a natural pace.".into();
            }
            _ => {}
        }
        if !self.has_access {
            return "Allow Accessibility to type in other apps.".into();
        }
        if self.phrases().enabled {
            return "Pause between each of your saved phrases.".into();
        }
        let hint = self.active_shortcut_hint();
        if !hint.is_empty() {
            return format!("Click a field and press {hint}.");
        }
        "Start dictation, then click a text field.".into()
    }

    pub fn primary_action(&self) -> PrimaryAction {
        match self.phase {
            Phase::Starting => PrimaryAction::Cancel,
            Phase::Recording => PrimaryAction::Stop {
                preview: self.preview_only,
            },
            Phase::Reading => PrimaryAction::Finishing,
            _ if !self.pending.is_empty() && self.has_access => PrimaryAction::Insert,
            _ if self.camera_access != CameraAccess::Authorized && self.pending.is_empty() => {
                PrimaryAction::SetUpCamera
            }
            _ if !self.has_access => PrimaryAction::EnableTyping,
            _ => PrimaryAction::Start,
        }
    }

    /// Runs the primary action. `external_app` is true when another app is frontmost, so text
    /// can go straight into it. Returns true when the main window should get out of the way so
    /// the user can pick a text field.
    pub fn perform_primary(&mut self, external_app: bool) -> bool {
        match self.primary_action() {
            PrimaryAction::Cancel => self.cancel(),
            PrimaryAction::Stop { .. } => self.stop(),
            PrimaryAction::Finishing => {}
            PrimaryAction::Insert if external_app => self.insert_pending(),
            PrimaryAction::Insert => return true,
            PrimaryAction::SetUpCamera => self.show_setup(SetupStep::Camera),
            PrimaryAction::EnableTyping => self.show_setup(SetupStep::Typing),
            PrimaryAction::Start => {
                if !self.can_configure() || !self.pending.is_empty() {
                    return false;
                }
                if external_app {
                    self.toggle();
                } else {
                    self.start_from_window();
                    return true;
                }
            }
        }
        false
    }

    pub fn show_sheet(&mut self, sheet: Sheet) {
        if self.can_configure() {
            self.sheet = Some(sheet);
        }
    }

    pub fn close_sheet(&mut self) {
        self.sheet = None;
        self.capturing_shortcut = false;
    }

    pub fn show_setup(&mut self, step: SetupStep) {
        if !self.phase.is_active() {
            self.repair_checked = false;
            self.refresh_access();
            self.setup = Some(step);
        }
    }

    pub fn finish_setup(&mut self) {
        self.setup = None;
        self.store.data.completed_setup = true;
        let _ = self.store.save();
    }

    pub fn refresh_access(&mut self) {
        self.camera_access = self.capture.access_status();
        self.has_access = self.inserter.has_access();
    }

    pub fn request_camera(&mut self) -> CameraAccess {
        self.camera_access = self.capture.request_access();
        self.camera_access
    }

    pub fn start_from_window(&mut self) {
        if self.phase.is_active() {
            return;
        }
        self.setup = None;
        self.reset_output();
        self.phase = Phase::Waiting;
    }

    pub fn preview_camera(&mut self) {
        if self.phase.is_active() || self.sheet.is_some() || !self.pending.is_empty() {
            return;
        }
        self.start_dictation(true);
    }

    pub fn toggle(&mut self) {
        if self.sheet.is_some() {
            return;
        }
        match self.phase {
            Phase::Starting => self.cancel(),
            Phase::Recording => self.stop(),
            Phase::Reading => {}
            _ => self.start_dictation(false),
        }
    }

    pub fn start_dictation(&mut self, preview_only: bool) {
        self.setup = None;
        self.refresh_access();
        self.reset_output();
        self.preview_only = preview_only;
        self.seconds = 0;
        self.phase = Phase::Starting;

        if self.camera_access != CameraAccess::Authorized {
            self.camera_access = self.capture.request_access();
        }
        if self.camera_access != CameraAccess::Authorized {
            self.phase = Phase::Problem("Allow camera access".into());
            return;
        }

        if let Err(err) = self.capture.start() {
            self.phase = Phase::Problem(err);
            return;
        }

        self.destination = if preview_only {
            None
        } else {
            self.inserter.frontmost_app_name()
        };
        let lang = self.language();
        let phrases = self.phrases();
        self.recognizer.start_stream(lang, &phrases);
        self.phase = Phase::Recording;
        self.tick_stub();
    }

    /// Advances the stub capture + recognition stream by one tick while recording.
    pub fn tick_stub(&mut self) {
        if self.phase != Phase::Recording {
            return;
        }
        if let Some(frame) = self.capture.next_frame() {
            self.has_preview_frame = frame.face_visible;
            if let Some(step) = self.recognizer.feed_frame(&frame) {
                self.draft = step.draft;
            }
        }
    }

    pub fn stop(&mut self) {
        if self.phase != Phase::Recording {
            return;
        }
        self.capture.stop();
        self.has_preview_frame = false;
        self.phase = Phase::Reading;

        let text = self.recognizer.finish().unwrap_or_else(|| self.draft.clone());
        self.draft.clear();
        if text.trim().is_empty() {
            self.phase = Phase::Problem("No words recognized".into());
            return;
        }
        self.transcript = text.clone();
        if self.preview_only {
            self.pending = text;
            self.phase = Phase::Review;
            return;
        }
        match self.inserter.insert_text(&text) {
            InsertOutcome::Inserted => {
                self.pending.clear();
                self.phase = Phase::Inserted;
            }
            InsertOutcome::NoAccess | InsertOutcome::NoField | InsertOutcome::Rejected => {
                self.pending = text;
                self.destination = None;
                self.phase = Phase::Review;
            }
        }
    }

    pub fn insert_pending(&mut self) {
        if self.phase.is_active() || self.pending.is_empty() {
            return;
        }
        self.refresh_access();
        if !self.has_access {
            self.show_setup(SetupStep::Typing);
            return;
        }
        let text = self.pending.clone();
        match self.inserter.insert_text(&text) {
            InsertOutcome::Inserted => {
                self.destination = self.inserter.frontmost_app_name();
                self.pending.clear();
                self.phase = Phase::Inserted;
            }
            InsertOutcome::NoAccess => self.show_setup(SetupStep::Typing),
            InsertOutcome::NoField | InsertOutcome::Rejected => {
                self.phase = Phase::Problem("Choose an editable field".into());
            }
        }
    }

    pub fn cancel(&mut self) {
        self.capture.stop();
        self.has_preview_frame = false;
        self.draft.clear();
        self.reset_output();
        self.phase = Phase::Idle;
    }

    pub fn clear(&mut self) {
        self.reset_output();
        self.phase = Phase::Idle;
    }

    /// Cycle through visual states for shell verification / demo.
    pub fn show_demo_problem(&mut self, msg: impl Into<String>) {
        self.capture.stop();
        self.has_preview_frame = false;
        self.draft.clear();
        self.transcript.clear();
        self.pending.clear();
        self.phase = Phase::Problem(msg.into());
    }

    pub fn simulate_pending_review(&mut self) {
        self.capture.stop();
        self.has_preview_frame = false;
        self.draft.clear();
        let text = match self.language() {
            Language::English => "and send the revised contract by Friday".to_string(),
            Language::Spanish => "y envía el contrato revisado el viernes".to_string(),
        };
        self.transcript = text.clone();
        self.pending = text;
        self.destination = None;
        self.phase = Phase::Review;
    }

    /// Same rule as `updateStatus` in `Sources/Comilla/App.swift`.
    pub fn should_show_hud(&self, main_window_visible_and_active: bool) -> bool {
        self.setup.is_none() && self.phase != Phase::Idle && !main_window_visible_and_active
    }

    pub fn sync_shortcuts_to_store(&mut self) {
        self.store.data.shortcuts = self.shortcuts.iter().map(|s| s.pref.clone()).collect();
        let _ = self.store.save();
    }

    fn reset_output(&mut self) {
        self.transcript.clear();
        self.draft.clear();
        self.pending.clear();
        self.destination = None;
        self.preview_only = false;
        self.has_preview_frame = false;
        self.seconds = 0;
    }
}

pub fn format_duration(seconds: u32) -> String {
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictation_happy_path_inserts_text() {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let mut state = DictationState::new(store);
        assert_eq!(state.phase, Phase::Idle);

        state.toggle();
        assert_eq!(state.phase, Phase::Recording);
        assert!(!state.draft.is_empty());

        state.tick_stub();
        state.stop();
        assert_eq!(state.phase, Phase::Inserted);
        assert!(!state.transcript.is_empty());
        assert!(state.pending.is_empty());
    }

    #[test]
    fn dictation_rejected_insert_holds_pending_for_review() {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let mut inserter = StubTextInserter::default();
        inserter.next_outcome = InsertOutcome::NoField;
        let mut state = DictationState::with_backends(
            store,
            Box::new(StubCaptureSource::default()),
            Box::new(StubRecognizer::default()),
            Box::new(inserter),
        );

        state.toggle();
        state.stop();
        assert_eq!(state.phase, Phase::Review);
        assert!(!state.pending.is_empty());
        assert_eq!(state.pending, state.transcript);
    }

    fn ready_state() -> DictationState {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        DictationState::new(store)
    }

    #[test]
    fn start_from_window_asks_for_a_field_and_from_menu_records() {
        let mut state = ready_state();
        assert_eq!(state.primary_action(), PrimaryAction::Start);
        assert!(state.perform_primary(false));
        assert_eq!(state.phase, Phase::Waiting);

        let mut state = ready_state();
        assert!(!state.perform_primary(true));
        assert_eq!(state.phase, Phase::Recording);
        assert_eq!(state.primary_action(), PrimaryAction::Stop { preview: false });
    }

    #[test]
    fn pending_text_needs_another_app_before_it_is_inserted() {
        let mut state = ready_state();
        state.simulate_pending_review();
        assert_eq!(state.primary_action(), PrimaryAction::Insert);
        assert!(state.perform_primary(false));
        assert_eq!(state.phase, Phase::Review);
        assert!(!state.perform_primary(true));
        assert_eq!(state.phase, Phase::Inserted);
    }

    #[test]
    fn hud_hides_only_while_the_window_is_in_front() {
        let mut state = ready_state();
        assert!(!state.should_show_hud(false));
        state.toggle();
        assert!(state.should_show_hud(false));
        assert!(!state.should_show_hud(true));
    }

    #[test]
    fn denied_camera_surfaces_problem() {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let mut capture = StubCaptureSource::default();
        capture.access = CameraAccess::Denied;
        let mut state = DictationState::with_backends(
            store,
            Box::new(capture),
            Box::new(StubRecognizer::default()),
            Box::new(StubTextInserter::default()),
        );

        state.toggle();
        assert_eq!(state.phase, Phase::Problem("Allow camera access".into()));
    }

    #[test]
    fn setup_first_step_matches_swift_logic() {
        assert_eq!(
            SetupStep::first(CameraAccess::NotDetermined, true),
            Some(SetupStep::Camera)
        );
        assert_eq!(
            SetupStep::first(CameraAccess::Authorized, false),
            Some(SetupStep::Typing)
        );
        assert_eq!(SetupStep::first(CameraAccess::Authorized, true), None);
    }

    #[test]
    fn format_duration_zero_pads_seconds() {
        assert_eq!(format_duration(0), "0:00");
        assert_eq!(format_duration(12), "0:12");
        assert_eq!(format_duration(75), "1:15");
    }
}
