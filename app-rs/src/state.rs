use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui_kit::RenderImage;

use crate::live_words::LiveWords;
use crate::backends::{
    CameraAccess, CaptureSource, DownloadEvent, InsertOutcome, ModelDownloader, PreviewFrame,
    ReadFailure, Recognizer, StubCaptureSource, StubModelDownloader, StubRecognizer,
    StubTextInserter, TextInserter, Transcript,
};
use crate::models::{DownloadStage, ModelFailure, ModelFiles, ModelSetup};
use crate::history::{DictationLog, Entry as HistoryEntry, InsertFailure};
use crate::platform::{self, PrivacyPane};
use crate::services::hotkeys::format_shortcut_label;
use crate::store::{Language, LocalStore, PhraseList, ShortcutPref};

/// The watchdog limits, as in `watchCamera` in `Sources/Comilla/Dictation.swift`.
const FRAME_GAP: Duration = Duration::from_secs(4);
const FACE_GAP: Duration = Duration::from_secs(12);
const MAX_SECONDS: u64 = 120;
/// The camera opens off the UI thread here, so the limits above start with its first frame.
/// This bounds the wait for that frame, which covers loading the face models.
const START_GAP: Duration = Duration::from_secs(30);

/// When the camera and the face were last heard from during one dictation.
#[derive(Debug, Clone, Copy)]
struct Watch {
    opened: Instant,
    /// The first frame.
    live_since: Option<Instant>,
    last_frame: Instant,
    last_face: Instant,
}

impl Watch {
    fn new(now: Instant) -> Self {
        Self {
            opened: now,
            live_since: None,
            last_frame: now,
            last_face: now,
        }
    }

    fn frame(&mut self, now: Instant, face_visible: bool) {
        let first = self.live_since.is_none();
        self.live_since.get_or_insert(now);
        self.last_frame = now;
        if first || face_visible {
            self.last_face = now;
        }
    }
}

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
    /// What has been typed of the utterance being read.
    live: LiveWords,
    /// An insert failed, so the captured field gets nothing more.
    typing_stopped: bool,
    pub destination: Option<String>,
    pub preview_only: bool,
    pub has_preview_frame: bool,
    /// The newest camera picture. Only set while the camera is on.
    pub preview: Option<Arc<RenderImage>>,
    /// Replaced pictures the shell still has to drop from GPU memory.
    retired_previews: Vec<Arc<RenderImage>>,
    /// The camera is on for the camera setup step, not for a dictation.
    pub setup_preview: bool,
    setup_preview_failed: bool,
    pub seconds: u32,
    /// Off for `--transcribe`, which reads a whole recording of any length.
    pub watchdog: bool,
    watch: Watch,
    pub camera_access: CameraAccess,
    pub has_access: bool,
    pub shortcuts: Vec<ShortcutStatus>,
    pub repair_checked: bool,
    /// Global shortcuts are released while Settings records a new one.
    pub capturing_shortcut: bool,
    pub capture: Box<dyn CaptureSource>,
    pub recognizer: Box<dyn Recognizer>,
    pub inserter: Box<dyn TextInserter>,
    pub models: ModelFiles,
    pub languages: Vec<Language>,
    /// Set while no language model is installed; it replaces every other screen.
    pub model_setup: Option<ModelSetup>,
    pub downloader: Box<dyn ModelDownloader>,
    /// In-memory dictation log; written to history.jsonl only if recording is on.
    log: Option<DictationLog>,
    /// Last held history entry, so a later insert can mark it done.
    held: Option<HistoryEntry>,
    /// The held words as they were read. `pending` is what the user has made of
    /// them, and may be empty while they are still being edited.
    held_words: String,
    /// A camera picture reached the preview this dictation, like Swift's
    /// `lastPreview.isFinite` for the no-motion message.
    saw_frame: bool,
    /// `IsSecureEventInputEnabled` on macOS, false elsewhere. History is never
    /// written while it is on.
    secure_input: Arc<dyn Fn() -> bool + Send + Sync>,
    /// Watching System Settings for a permission grant, like `accessCheck`.
    access_poll: Option<AccessPoll>,
}

/// The pane just opened and how long to keep watching for the grant.
#[derive(Debug, Clone, Copy)]
struct AccessPoll {
    pane: PrivacyPane,
    deadline: Instant,
    last: Instant,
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
            live: LiveWords::default(),
            typing_stopped: false,
            destination: None,
            preview_only: false,
            has_preview_frame: false,
            preview: None,
            retired_previews: Vec::new(),
            setup_preview: false,
            setup_preview_failed: false,
            seconds: 0,
            watchdog: true,
            watch: Watch::new(Instant::now()),
            camera_access,
            has_access,
            shortcuts,
            repair_checked: false,
            capturing_shortcut: false,
            capture,
            recognizer,
            inserter,
            models: ModelFiles::preinstalled(),
            languages: Language::ALL.to_vec(),
            model_setup: None,
            downloader: Box::new(StubModelDownloader::default()),
            log: None,
            held: None,
            held_words: String::new(),
            saw_frame: false,
            secure_input: Arc::new(|| false),
            access_poll: None,
        };
        if !state.store.data.completed_setup {
            state.setup = SetupStep::first(state.camera_access, state.has_access);
        }
        let lang = state.language();
        let phrases = state.phrases();
        let _ = state.recognizer.prepare(lang, &phrases);
        state
    }

    /// Replaces the model lookup, opening model setup when nothing is installed.
    pub fn with_models(mut self, models: ModelFiles, downloader: Box<dyn ModelDownloader>) -> Self {
        self.models = models;
        self.downloader = downloader;
        self.refresh_models();
        self
    }

    /// Overrides the secure-keyboard probe. The real state wires the platform
    /// call; tests drive it.
    pub fn with_secure_input(
        mut self,
        probe: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Self {
        self.secure_input = Arc::new(probe);
        self
    }

    fn refresh_models(&mut self) {
        self.languages = self.models.languages();
        match self.languages.first() {
            None => {
                self.sheet = None;
                self.model_setup = Some(self.models.setup());
            }
            Some(&first) => {
                self.model_setup = None;
                if !self.languages.contains(&self.language()) {
                    self.store.data.language = first;
                    let phrases = self.phrases();
                    let _ = self.recognizer.prepare(first, &phrases);
                }
            }
        }
    }

    /// The model setup button: start, cancel or retry the download.
    pub fn toggle_model_download(&mut self) {
        let Some(setup) = &self.model_setup else {
            return;
        };
        if setup.manual.is_some() {
            // Nothing to download: look for the files again.
            self.refresh_models();
        } else if setup.stage.is_some() {
            self.cancel_model_download();
        } else {
            self.downloader.start();
            self.model_setup = Some(ModelSetup {
                stage: Some(DownloadStage::Downloading),
                ..ModelSetup::default()
            });
        }
    }

    pub fn cancel_model_download(&mut self) {
        if self.model_setup.is_some() {
            self.downloader.cancel();
            self.model_setup = Some(self.models.setup());
        }
    }

    /// Applies pending download events. True once, when the app becomes ready to dictate.
    pub fn tick_download(&mut self) -> bool {
        if self.model_setup.as_ref().is_none_or(|s| s.stage.is_none()) {
            return false;
        }
        let failure = match self.downloader.poll() {
            None => return false,
            Some(DownloadEvent::Progress { stage, percent }) => {
                self.model_setup = Some(ModelSetup {
                    stage: Some(stage),
                    percent,
                    ..ModelSetup::default()
                });
                return false;
            }
            Some(DownloadEvent::Failed(failure)) => failure.message().to_string(),
            Some(DownloadEvent::Finished) => match self.models.install_stub() {
                Ok(()) => {
                    self.refresh_models();
                    if self.model_setup.is_none() {
                        if !self.store.data.completed_setup {
                            self.refresh_access();
                            self.setup = SetupStep::first(self.camera_access, self.has_access);
                        }
                        return true;
                    }
                    ModelFailure::Conversion.message().to_string()
                }
                Err(_) => ModelFailure::Conversion.message().to_string(),
            },
        };
        self.model_setup = Some(ModelSetup {
            error: Some(failure),
            ..ModelSetup::default()
        });
        false
    }

    pub fn language(&self) -> Language {
        self.store.data.language
    }

    pub fn set_language(&mut self, language: Language) {
        if !self.languages.contains(&language) {
            return;
        }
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
        self.model_setup.is_none()
            && self.setup.is_none()
            && !self.phase.is_active()
            && self.sheet.is_none()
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
        if self.model_setup.is_some() {
            return "Set up English".into();
        }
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
            _ if self.holding_for_insert() && self.has_access => PrimaryAction::Insert,
            _ if self.camera_access != CameraAccess::Authorized && !self.holding_for_insert() => {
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
            PrimaryAction::Insert if !self.pending_insertable() => {}
            PrimaryAction::Insert if external_app => self.insert_pending(),
            PrimaryAction::Insert => return true,
            PrimaryAction::SetUpCamera => self.show_setup(SetupStep::Camera),
            PrimaryAction::EnableTyping => self.show_setup(SetupStep::Typing),
            PrimaryAction::Start => {
                if !self.can_configure() || self.holding_for_insert() {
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
        let camera = self.capture.access_status();
        let typing = self.inserter.has_access();
        self.update_access(camera, typing);
    }

    /// Records the permissions and moves the setup guide past one that was just granted, like
    /// `updateAccess` in `Sources/Comilla/Dictation.swift`.
    fn update_access(&mut self, camera: CameraAccess, typing: bool) {
        let gained_typing = !self.has_access && typing;
        let gained_camera = self.camera_access != CameraAccess::Authorized
            && camera == CameraAccess::Authorized;
        self.has_access = typing;
        self.camera_access = camera;
        let next = SetupStep::first(camera, typing).unwrap_or(SetupStep::Practice);
        match self.setup {
            Some(SetupStep::Practice) => self.setup = Some(next),
            Some(SetupStep::Camera) if gained_camera => self.setup = Some(next),
            Some(SetupStep::Typing | SetupStep::Repair) if gained_typing => {
                // Held words take the screen back, so they can be inserted.
                let held = !self.pending.is_empty() || self.holding_for_insert();
                self.setup = (!held).then_some(next);
            }
            _ => {}
        }
    }

    /// `Dictation.openSettings` in `Sources/Comilla/Dictation.swift`: prompt for
    /// Accessibility trust when needed, open the pane, then watch for the grant.
    pub fn open_privacy_settings(&mut self, pane: PrivacyPane) {
        self.refresh_access();
        if pane == PrivacyPane::Accessibility && !self.has_access {
            platform::prompt_accessibility_trust();
        }
        platform::open_privacy_settings(pane);
        self.watch_access(pane);
    }

    /// Starts watching a privacy pane for the grant, like the `accessCheck`
    /// task in `Dictation.openSettings`. Pair with `platform::open_privacy_settings`.
    pub fn watch_access(&mut self, pane: PrivacyPane) {
        let now = Instant::now();
        self.access_poll = Some(AccessPoll {
            pane,
            deadline: now + Duration::from_secs(90),
            last: now,
        });
    }

    /// One step of the access poll: refreshes about once a second for 90 s,
    /// like Swift. True when it refreshed, so the shell can redraw.
    pub fn tick_access_poll(&mut self) -> bool {
        let Some(mut poll) = self.access_poll else {
            return false;
        };
        let now = Instant::now();
        if now >= poll.deadline {
            self.access_poll = None;
            return false;
        }
        if now.duration_since(poll.last) < Duration::from_secs(1) {
            return false;
        }
        poll.last = now;
        self.access_poll = Some(poll);
        self.refresh_access();
        let granted = match poll.pane {
            PrivacyPane::Accessibility => self.has_access,
            PrivacyPane::Camera => self.camera_access == CameraAccess::Authorized,
        };
        if granted {
            self.access_poll = None;
        }
        true
    }

    pub fn request_camera(&mut self) -> CameraAccess {
        self.capture.request_access();
        self.refresh_access();
        self.camera_access
    }

    pub fn start_from_window(&mut self) {
        if self.phase.is_active() || self.model_setup.is_some() {
            return;
        }
        self.setup = None;
        self.reset_output();
        self.phase = Phase::Waiting;
    }

    pub fn preview_camera(&mut self) {
        if self.phase.is_active() || self.sheet.is_some() || self.holding_for_insert() {
            return;
        }
        self.start_dictation(true);
    }

    pub fn toggle(&mut self) {
        if self.sheet.is_some() || self.model_setup.is_some() {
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
        // The model can vanish while the app runs; go back to setup rather than record.
        if !self.models.languages().contains(&self.language()) {
            self.refresh_models();
            if self.model_setup.is_some() {
                return;
            }
        }
        self.setup = None;
        self.refresh_access();
        if self.setup_preview {
            self.stop_camera();
        }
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

        let app = if preview_only {
            None
        } else {
            self.inserter.frontmost_app()
        };
        // Take the target field before anything can move focus.
        let field = if preview_only {
            self.inserter.release();
            false
        } else {
            self.inserter.begin()
        };
        // The HUD shows the name; history records the bundle identifier, and
        // only when a field was actually captured, like `Dictation.start`.
        self.destination = if field {
            app.as_ref().and_then(|app| app.name.clone())
        } else {
            None
        };
        let lang = self.language();
        let phrases = self.phrases();
        self.recognizer.set_decode_bonus(self.decode_bonus());
        // A preview is practice, and secure input can mean a password. Keep neither.
        if !preview_only
            && self.store.data.history.record_enabled
            && !(self.secure_input)()
        {
            let mut log = DictationLog::new(lang.key(), self.model_version());
            if field {
                log.destination_app = app.and_then(|app| app.bundle_id);
            }
            self.log = Some(log);
        } else {
            self.log = None;
        }
        if let Err(err) = self.recognizer.start_stream(lang, &phrases) {
            self.stop_camera();
            self.phase = Phase::Problem(err);
            return;
        }
        self.phase = Phase::Recording;
        self.watch = Watch::new(Instant::now());
        self.tick();
    }

    /// Moves frames from capture to recognition while recording, and collects the final text
    /// while reading.
    pub fn tick(&mut self) {
        self.tick_at(Instant::now());
    }

    fn tick_at(&mut self, now: Instant) {
        if self.setup_preview {
            // Setup only looks at the picture; the crops are thrown away.
            let frame = self.capture.next_frame();
            if let Some(frame) = &frame
                && (frame.error.is_some() || frame.ended)
            {
                self.stop_camera();
                self.setup_preview_failed = true;
                return;
            }
            if frame.is_some_and(|frame| frame.tracking_lost) {
                self.drop_preview();
            }
            self.take_preview();
            return;
        }
        match self.phase {
            Phase::Recording => {
                if let Some(error) = self.pump_capture(now) {
                    self.fail(error);
                } else {
                    self.take_preview();
                    self.deliver_readings();
                    self.watch_camera(now);
                }
            }
            Phase::Reading => {
                let transcript = self.recognizer.poll_transcript();
                self.complete(transcript);
            }
            _ => {}
        }
    }

    /// Ends a dictation that lost its camera or face, or ran too long.
    fn watch_camera(&mut self, now: Instant) {
        if !self.watchdog {
            return;
        }
        let Some(since) = self.watch.live_since else {
            if now.saturating_duration_since(self.watch.opened) > START_GAP {
                self.fail("Camera disconnected".into());
            }
            return;
        };
        let elapsed = now.saturating_duration_since(since).as_secs();
        self.seconds = elapsed as u32;
        if now.saturating_duration_since(self.watch.last_frame) > FRAME_GAP {
            self.fail("Camera disconnected".into());
        } else if now.saturating_duration_since(self.watch.last_face) > FACE_GAP {
            self.fail("Face not visible".into());
        } else if elapsed >= MAX_SECONDS {
            // Not a problem: what was said is still read and typed.
            self.stop();
        }
    }

    /// Stops a dictation with a problem. Typed and held words stay.
    fn fail(&mut self, problem: String) {
        self.stop_camera();
        self.recognizer.cancel();
        self.inserter.release();
        self.draft.clear();
        self.log = None;
        self.phase = Phase::Problem(problem);
    }

    /// Turns the camera on for the camera setup step while its window is on screen, and off
    /// again on leaving either. Returns true when something visible changed.
    pub fn sync_setup_preview(&mut self, window_visible: bool) -> bool {
        let wanted = window_visible
            && self.setup == Some(SetupStep::Camera)
            && self.model_setup.is_none()
            && self.camera_access == CameraAccess::Authorized
            && !self.phase.is_active();
        if !wanted {
            self.setup_preview_failed = false;
            let was_on = self.setup_preview;
            if was_on {
                self.stop_camera();
            }
            return was_on;
        }
        if self.setup_preview || self.setup_preview_failed {
            return false;
        }
        match self.capture.start() {
            Ok(()) => self.setup_preview = true,
            Err(err) => {
                eprintln!("camera preview: {err}");
                self.setup_preview_failed = true;
            }
        }
        true
    }

    pub fn take_retired_previews(&mut self) -> Vec<Arc<RenderImage>> {
        std::mem::take(&mut self.retired_previews)
    }

    /// Picks up a new picture, more often than `tick` runs. Returns true when there was one.
    pub fn pump_preview(&mut self) -> bool {
        self.previewing() && self.take_preview()
    }

    /// How long to wait before the next [`pump_preview`](Self::pump_preview). While a picture is
    /// on screen the poll is well under a 30 fps frame interval, so crops are shown as they come
    /// instead of bunching on a slower timer.
    pub fn preview_poll(&self) -> Duration {
        Duration::from_millis(if self.previewing() { 16 } else { 40 })
    }

    fn previewing(&self) -> bool {
        self.setup_preview || self.phase == Phase::Recording
    }

    fn take_preview(&mut self) -> bool {
        let Some(image) = self.capture.preview_frame().and_then(render_image) else {
            return false;
        };
        self.saw_frame = true;
        self.retired_previews.extend(self.preview.replace(image));
        true
    }

    fn drop_preview(&mut self) {
        self.has_preview_frame = false;
        self.retired_previews.extend(self.preview.take());
    }

    /// Every way of turning the camera off goes through here, so no picture outlives it.
    fn stop_camera(&mut self) {
        self.capture.stop();
        self.setup_preview = false;
        self.drop_preview();
    }

    /// Returns the capture error, if it failed.
    fn pump_capture(&mut self, now: Instant) -> Option<String> {
        let frame = self.capture.next_frame()?;
        if frame.error.is_some() {
            return frame.error;
        }
        self.watch.frame(now, frame.face_visible);
        self.has_preview_frame = !frame.tracking_lost;
        if frame.tracking_lost {
            self.drop_preview();
        }
        if let Some(step) = self.recognizer.feed_frame(&frame) {
            self.draft = step.draft.clone();
            if !self.draft.is_empty() {
                if let Some(log) = &mut self.log {
                    log.reading(&self.draft, false);
                }
            }
        }
        None
    }

    pub fn stop(&mut self) {
        if self.phase != Phase::Recording {
            return;
        }
        // Frames that arrived since the last tick are still part of the sentence.
        let _ = self.pump_capture(Instant::now());
        self.stop_camera();
        if let Some(log) = &mut self.log {
            log.stop();
        }
        self.phase = Phase::Reading;
        let transcript = self.recognizer.finish();
        self.complete(transcript);
    }

    /// Types the words of each reading as they settle, like `run` in
    /// `Sources/Comilla/Recognizer.swift`.
    fn deliver_readings(&mut self) {
        for reading in self.recognizer.take_readings() {
            let mut live = self.live.clone();
            let chunk = live.update(&reading.text, reading.is_final);
            if !chunk.is_empty() && !self.write(&chunk, reading.is_final) {
                // Not typed, so keep these words open to later readings.
                self.draft = format!("{chunk} {}", live.draft()).trim_end().to_string();
                continue;
            }
            self.live = live;
            self.draft = self.live.draft();
        }
    }

    /// Returns false to keep the words of a partial reading open to corrections. After one failed
    /// insert nothing more is typed, so words never land out of order or in a field the user moved
    /// to. Finished words are held for review instead.
    fn write(&mut self, text: &str, is_final: bool) -> bool {
        if is_final {
            if let Some(log) = &mut self.log {
                log.reading(text, true);
            }
        }
        let outcome = if self.preview_only || self.typing_stopped {
            None
        } else {
            Some(self.inserter.insert_text(text))
        };
        let typed = outcome == Some(InsertOutcome::Inserted);
        if !typed {
            self.typing_stopped = true;
            self.destination = None;
            // The first failure is the one history counts, like `log?.failed`.
            if let (Some(outcome), Some(log)) = (outcome, self.log.as_mut()) {
                let failure = match outcome {
                    InsertOutcome::Inserted => None,
                    InsertOutcome::NoAccess => Some(InsertFailure::NoAccess),
                    InsertOutcome::NoField => Some(InsertFailure::NoField),
                    InsertOutcome::Rejected => Some(InsertFailure::Rejected),
                };
                if let Some(failure) = failure {
                    log.failed(failure);
                }
            }
            if !is_final {
                return false;
            }
            append_words(&mut self.pending, text);
            append_words(&mut self.held_words, text);
        }
        append_words(&mut self.transcript, text);
        true
    }

    fn complete(&mut self, transcript: Transcript) {
        // Words read before the end go first.
        self.deliver_readings();
        let rest = match transcript {
            Transcript::Pending => return,
            Transcript::Ready(rest) => rest,
        };
        self.draft.clear();
        let failure = match rest {
            Ok(rest) => {
                if !rest.trim().is_empty() {
                    self.write(&rest, true);
                }
                self.transcript.is_empty().then(|| {
                    let failure = if self.phrases().enabled {
                        ReadFailure::NoMatch
                    } else {
                        ReadFailure::NoWords
                    };
                    failure.message(self.saw_frame)
                })
            }
            Err(err) => Some(err.message(self.saw_frame)),
        };
        self.inserter.release();
        self.phase = match failure {
            Some(message) => {
                self.log = None;
                Phase::Problem(message)
            }
            None if self.pending.is_empty() => {
                self.finish_log(false);
                Phase::Inserted
            }
            None => {
                self.finish_log(true);
                Phase::Review
            }
        };
    }

    /// True while untyped words wait to be inserted or cleared.
    pub fn holding_for_insert(&self) -> bool {
        !self.held_words.is_empty()
    }

    pub fn pending_insertable(&self) -> bool {
        !self.pending.trim().is_empty()
    }

    /// Replaces the held words during review. Ignored unless words are waiting.
    pub fn revise_pending(&mut self, text: impl Into<String>) {
        if self.holding_for_insert() && !self.phase.is_active() {
            self.pending = text.into();
        }
    }

    /// Types the held words as edited. A change made first is recorded as a
    /// correction, like `finishHeldInsert` in `Sources/Comilla/Dictation.swift`.
    pub fn insert_pending(&mut self) {
        if self.phase.is_active() || !self.pending_insertable() {
            return;
        }
        self.refresh_access();
        if !self.has_access {
            self.show_setup(SetupStep::Typing);
            return;
        }
        let text = self.pending.clone();
        // The frontmost app is read before the insert, like `externalApp`.
        let app = self.inserter.frontmost_app();
        self.inserter.release();
        match self.inserter.insert_text(&text) {
            InsertOutcome::Inserted => {
                self.destination = app.as_ref().and_then(|app| app.name.clone());
                let held_words = std::mem::take(&mut self.held_words);
                if text != held_words {
                    if let Some(start) = self.transcript.rfind(&held_words) {
                        self.transcript
                            .replace_range(start..start + held_words.len(), &text);
                    }
                }
                if let (Some(entry), Some(history)) =
                    (self.held.take(), self.store.history_store())
                {
                    history.inserted(
                        self.store.data.history.record_enabled,
                        entry,
                        &held_words,
                        &text,
                        app.and_then(|app| app.bundle_id),
                    );
                }
                self.pending.clear();
                self.phase = Phase::Inserted;
            }
            InsertOutcome::NoAccess => {
                if let Some(history) = self.store.history_store() {
                    history.insert_failed(
                        self.store.data.history.record_enabled,
                        InsertFailure::NoAccess,
                    );
                }
                self.show_setup(SetupStep::Typing);
            }
            InsertOutcome::NoField => {
                if let Some(history) = self.store.history_store() {
                    history.insert_failed(
                        self.store.data.history.record_enabled,
                        InsertFailure::NoField,
                    );
                }
                self.phase = Phase::Problem("Choose an editable field".into());
            }
            InsertOutcome::Rejected => {
                if let Some(history) = self.store.history_store() {
                    history.insert_failed(
                        self.store.data.history.record_enabled,
                        InsertFailure::Rejected,
                    );
                }
                self.phase = Phase::Problem("Choose an editable field".into());
            }
        }
    }

    pub fn cancel(&mut self) {
        self.stop_camera();
        self.recognizer.cancel();
        self.inserter.release();
        self.draft.clear();
        self.reset_output();
        self.phase = Phase::Idle;
    }

    /// Cancels a dictation that can no longer go on: the window closed, or the Mac or its
    /// screen is going to sleep, or another user took over the session.
    pub fn interrupt(&mut self) {
        if self.phase.is_active() || self.phase == Phase::Waiting {
            self.cancel();
        }
    }

    pub fn clear(&mut self) {
        self.reset_output();
        self.phase = Phase::Idle;
    }

    /// Cycle through visual states for shell verification / demo.
    pub fn show_demo_problem(&mut self, msg: impl Into<String>) {
        self.stop_camera();
        self.recognizer.cancel();
        self.draft.clear();
        self.transcript.clear();
        self.pending.clear();
        self.held_words.clear();
        self.phase = Phase::Problem(msg.into());
    }

    pub fn simulate_pending_review(&mut self) {
        self.stop_camera();
        self.recognizer.cancel();
        self.draft.clear();
        let text = match self.language() {
            Language::English => "and send the revised contract by Friday".to_string(),
            Language::Spanish => "y envía el contrato revisado el viernes".to_string(),
        };
        self.transcript = text.clone();
        self.held_words = text.clone();
        self.pending = text;
        self.destination = None;
        self.phase = Phase::Review;
    }

    /// Same rule as `updateStatus` in `Sources/Comilla/App.swift`.
    pub fn should_show_hud(&self, main_window_visible_and_active: bool) -> bool {
        self.model_setup.is_none()
            && self.setup.is_none()
            && self.phase != Phase::Idle && !main_window_visible_and_active
    }

    pub fn sync_shortcuts_to_store(&mut self) {
        self.store.data.shortcuts = self.shortcuts.iter().map(|s| s.pref.clone()).collect();
        let _ = self.store.save();
    }

    fn reset_output(&mut self) {
        self.transcript.clear();
        self.draft.clear();
        self.pending.clear();
        self.live = LiveWords::default();
        self.typing_stopped = false;
        self.destination = None;
        self.preview_only = false;
        self.has_preview_frame = false;
        self.saw_frame = false;
        self.seconds = 0;
        self.log = None;
        self.held = None;
        self.held_words.clear();
    }

    pub fn set_record_history(&mut self, on: bool) {
        self.store.data.history.record_enabled = on;
        if !on {
            self.store.data.history.learn_enabled = false;
            self.store.forget_profile();
        }
        let _ = self.store.save();
    }

    pub fn set_learn_history(&mut self, on: bool) {
        if !self.store.data.history.record_enabled {
            return;
        }
        self.store.data.history.learn_enabled = on;
        if !on {
            self.store.forget_profile();
        }
        let _ = self.store.save();
    }

    fn model_version(&self) -> String {
        let lang = self.language().key();
        let kind = if self.store.data.model.use_custom {
            "custom"
        } else {
            "default"
        };
        // Never the custom file's name; the app version, like `modelVersion`.
        format!("{lang}-{kind}@{}", env!("CARGO_PKG_VERSION"))
    }

    /// Empty when learning is off or the profile has nothing to say.
    fn decode_bonus(&self) -> Vec<i32> {
        let Some(history) = self.store.history_store() else {
            return Vec::new();
        };
        if !self.store.may_learn() {
            history.forget_profile();
            return Vec::new();
        }
        let tokens = self.models.token_table();
        crate::personalization::bonus_vector(&history, &self.store, self.language(), &tokens)
    }

    fn finish_log(&mut self, held: bool) {
        let Some(log) = self.log.take() else {
            return;
        };
        // Secure input can switch on mid-dictation; `saveLog` checks again.
        if (self.secure_input)() {
            return;
        }
        let Some(history) = self.store.history_store() else {
            return;
        };
        let text = self.transcript.clone();
        if text.trim().is_empty() {
            return;
        }
        let entry = log.save(
            &history,
            self.store.data.history.record_enabled,
            &text,
            held,
        );
        if held {
            self.held = Some(entry);
        }
        if self.store.may_learn() {
            let _ = crate::personalization::profile(&history, &self.store);
        }
    }
}

fn append_words(text: &mut String, more: &str) {
    if !text.is_empty() {
        text.push(' ');
    }
    text.push_str(more);
}

fn render_image(frame: PreviewFrame) -> Option<Arc<RenderImage>> {
    let buffer = image::RgbaImage::from_raw(frame.width, frame.height, frame.bgra)?;
    Some(Arc::new(RenderImage::new([image::Frame::new(buffer)])))
}

pub fn format_duration(seconds: u32) -> String {
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;

    use super::*;
    use crate::backends::{
        FrontmostApp, MouthFrameMeta, PreviewFrame, Reading, RecognitionStep,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn dictation_happy_path_inserts_text() {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let mut state = DictationState::new(store);
        assert_eq!(state.phase, Phase::Idle);

        state.toggle();
        assert_eq!(state.phase, Phase::Recording);
        assert!(!state.draft.is_empty());

        state.tick();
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

    /// A camera that sends what the test queued, and nothing otherwise.
    #[derive(Clone, Default)]
    struct Feed(Rc<RefCell<VecDeque<MouthFrameMeta>>>);

    impl Feed {
        fn frame(&self, face_visible: bool) {
            self.0.borrow_mut().push_back(MouthFrameMeta {
                face_visible,
                ..MouthFrameMeta::default()
            });
        }
    }

    impl CaptureSource for Feed {
        fn access_status(&self) -> CameraAccess {
            CameraAccess::Authorized
        }

        fn request_access(&mut self) -> CameraAccess {
            CameraAccess::Authorized
        }

        fn start(&mut self) -> Result<(), String> {
            Ok(())
        }

        fn stop(&mut self) {}

        fn next_frame(&mut self) -> Option<MouthFrameMeta> {
            self.0.borrow_mut().pop_front()
        }
    }

    fn watched() -> (DictationState, Feed, Instant) {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let feed = Feed::default();
        let mut state = DictationState::with_backends(
            store,
            Box::new(feed.clone()),
            Box::new(StubRecognizer::default()),
            Box::new(StubTextInserter::default()),
        );
        state.toggle();
        (state, feed, Instant::now())
    }

    fn secs(seconds: u64) -> Duration {
        Duration::from_secs(seconds)
    }

    fn problem(text: &str) -> Phase {
        Phase::Problem(text.into())
    }

    #[test]
    fn a_camera_gap_of_over_four_seconds_is_a_disconnect() {
        let (mut state, feed, start) = watched();
        feed.frame(true);
        state.tick_at(start);
        state.tick_at(start + secs(4));
        assert_eq!(state.phase, Phase::Recording);
        state.tick_at(start + Duration::from_millis(4500));
        assert_eq!(state.phase, problem("Camera disconnected"));
    }

    #[test]
    fn a_face_gone_for_over_twelve_seconds_ends_the_dictation() {
        let (mut state, feed, start) = watched();
        feed.frame(true);
        state.tick_at(start);
        for second in 1..=12 {
            feed.frame(false);
            state.tick_at(start + secs(second));
        }
        assert_eq!(state.phase, Phase::Recording);
        feed.frame(false);
        state.tick_at(start + secs(13));
        assert_eq!(state.phase, problem("Face not visible"));
    }

    #[test]
    fn two_minutes_stop_the_dictation_and_type_it() {
        let (mut state, feed, start) = watched();
        for second in 0..120 {
            feed.frame(true);
            state.tick_at(start + secs(second));
        }
        assert_eq!((state.phase.clone(), state.seconds), (Phase::Recording, 119));
        feed.frame(true);
        state.tick_at(start + secs(120));
        assert_eq!(state.phase, Phase::Inserted);
        assert!(!state.transcript.is_empty());
    }

    #[test]
    fn the_limits_start_with_the_first_frame() {
        let (mut state, feed, start) = watched();
        state.tick_at(start + secs(20));
        assert_eq!((state.phase.clone(), state.seconds), (Phase::Recording, 0));
        feed.frame(false);
        state.tick_at(start + secs(21));
        state.tick_at(start + secs(24));
        assert_eq!((state.phase.clone(), state.seconds), (Phase::Recording, 3));
    }

    #[test]
    fn a_camera_that_never_sends_a_frame_is_a_disconnect() {
        let (mut state, _, start) = watched();
        state.tick_at(start + secs(31));
        assert_eq!(state.phase, problem("Camera disconnected"));
    }

    #[test]
    fn an_interruption_cancels_an_active_dictation_only() {
        let (mut state, _, _) = watched();
        state.interrupt();
        assert_eq!(state.phase, Phase::Idle);

        state.start_from_window();
        state.interrupt();
        assert_eq!(state.phase, Phase::Idle);

        state.simulate_pending_review();
        state.interrupt();
        assert_eq!(state.phase, Phase::Review);
    }

    #[test]
    fn the_setup_guide_moves_on_when_access_is_granted() {
        use CameraAccess::{Authorized, NotDetermined};
        let mut state = ready_state();
        let mut after = |step, before: (CameraAccess, bool), now: (CameraAccess, bool)| {
            (state.camera_access, state.has_access) = before;
            state.setup = Some(step);
            state.update_access(now.0, now.1);
            state.setup
        };
        use SetupStep::{Camera, Practice, Repair, Typing};
        let none = (NotDetermined, false);
        let camera = (Authorized, false);
        let both = (Authorized, true);
        assert_eq!(after(Camera, none, camera), Some(Typing));
        assert_eq!(after(Camera, (NotDetermined, true), both), Some(Practice));
        assert_eq!(after(Typing, camera, both), Some(Practice));
        assert_eq!(after(Repair, camera, both), Some(Practice));
        assert_eq!(after(Typing, none, (NotDetermined, true)), Some(Camera));
        // Nothing gained: the step the user opened stays.
        assert_eq!(after(Camera, camera, camera), Some(Camera));
        assert_eq!(after(Typing, both, both), Some(Typing));
        // Practice goes back when access is lost.
        assert_eq!(after(Practice, both, camera), Some(Typing));
    }

    #[test]
    fn granting_access_with_held_words_closes_the_guide() {
        let mut state = ready_state();
        state.simulate_pending_review();
        state.has_access = false;
        state.setup = Some(SetupStep::Typing);
        state.refresh_access();
        assert_eq!(state.setup, None);
        assert_eq!(state.phase, Phase::Review);
    }

    fn unmodelled_state(name: &str, downloader: StubModelDownloader) -> DictationState {
        let dir = std::env::temp_dir().join(format!("comilla-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        DictationState::new(LocalStore::in_memory())
            .with_models(ModelFiles::new(&dir), Box::new(downloader))
    }

    #[test]
    fn missing_model_blocks_dictation_until_downloaded() {
        let mut state = unmodelled_state("download", StubModelDownloader::default());
        assert!(!state.can_configure());
        assert_eq!(state.status(), "Set up English");
        state.toggle();
        state.preview_camera();
        assert_eq!(state.phase, Phase::Idle);

        state.toggle_model_download();
        let mut stages = Vec::new();
        let mut ready = false;
        for _ in 0..100 {
            ready |= state.tick_download();
            if let Some(stage) = state.model_setup.as_ref().and_then(|s| s.stage) {
                if stages.last() != Some(&stage) {
                    stages.push(stage);
                }
            }
        }
        assert!(ready);
        assert_eq!(
            stages,
            [
                DownloadStage::Downloading,
                DownloadStage::Checking,
                DownloadStage::Preparing
            ]
        );
        assert_eq!(state.model_setup, None);
        assert_eq!(state.languages, [Language::English]);
        state.set_language(Language::Spanish);
        assert_eq!(state.language(), Language::English);
    }

    #[test]
    fn failed_and_cancelled_downloads_can_be_retried() {
        let mut failing = StubModelDownloader::default();
        failing.failure = Some(ModelFailure::Checksum);
        let mut state = unmodelled_state("failure", failing);
        state.toggle_model_download();
        for _ in 0..100 {
            state.tick_download();
        }
        let setup = state.model_setup.clone().unwrap();
        assert_eq!(setup.action_title(), "Try again");
        assert_eq!(setup.detail(), ModelFailure::Checksum.message());

        state.toggle_model_download();
        state.toggle_model_download();
        assert_eq!(state.model_setup, Some(ModelSetup::default()));
        assert!(!state.tick_download());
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

    /// What the recognizer and the target field saw, shared with the test.
    #[derive(Default)]
    struct Script {
        /// Readings made and not yet taken.
        ready: VecDeque<Reading>,
        /// Read only once the user has stopped.
        last: Option<String>,
        fails: Option<ReadFailure>,
        /// The insert outcome once `accepts` inserts have gone through; `None`
        /// keeps inserting.
        failure: Option<InsertOutcome>,
        /// Whether `begin` finds a field.
        field: bool,
        /// Whether the inserter reports Accessibility access.
        access: bool,
        typed: Vec<String>,
        /// How many inserts succeed before the field rejects them.
        accepts: usize,
        attempts: usize,
    }

    #[derive(Clone)]
    struct Scripted(Rc<RefCell<Script>>);

    impl Scripted {
        /// A whole utterance.
        fn say(&self, text: &str) {
            self.read(text, true);
        }

        /// An utterance that is still being spoken.
        fn hear(&self, text: &str) {
            self.read(text, false);
        }

        fn read(&self, text: &str, is_final: bool) {
            self.0.borrow_mut().ready.push_back(Reading {
                text: text.into(),
                is_final,
            });
        }

        fn typed(&self) -> Vec<String> {
            self.0.borrow().typed.clone()
        }
    }

    impl Recognizer for Scripted {
        fn prepare(&mut self, _: Language, _: &PhraseList) -> Result<(), String> {
            Ok(())
        }

        fn start_stream(&mut self, _: Language, _: &PhraseList) -> Result<(), String> {
            Ok(())
        }

        fn feed_frame(&mut self, _: &MouthFrameMeta) -> Option<RecognitionStep> {
            None
        }

        fn take_readings(&mut self) -> Vec<Reading> {
            self.0.borrow_mut().ready.drain(..).collect()
        }

        fn finish(&mut self) -> Transcript {
            Transcript::Pending
        }

        fn poll_transcript(&mut self) -> Transcript {
            let mut script = self.0.borrow_mut();
            let last = script.last.take();
            script.ready.extend(last.map(|text| Reading {
                text,
                is_final: true,
            }));
            Transcript::Ready(script.fails.take().map_or(Ok(String::new()), Err))
        }
    }

    impl TextInserter for Scripted {
        fn has_access(&self) -> bool {
            self.0.borrow().access
        }

        fn frontmost_app(&self) -> Option<FrontmostApp> {
            Some(FrontmostApp {
                pid: 1,
                name: Some("Notes".into()),
                bundle_id: Some("com.example.notes".into()),
            })
        }

        fn begin(&mut self) -> bool {
            self.0.borrow().field
        }

        fn insert_text(&mut self, text: &str) -> InsertOutcome {
            let mut script = self.0.borrow_mut();
            script.attempts += 1;
            if !script.field {
                return InsertOutcome::NoField;
            }
            if let Some(failure) = script.failure {
                return failure;
            }
            if script.typed.len() == script.accepts {
                return InsertOutcome::Rejected;
            }
            script.typed.push(text.into());
            InsertOutcome::Inserted
        }
    }

    fn recording(accepts: usize) -> (DictationState, Scripted) {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        recording_into(store, accepts)
    }

    fn recording_into(store: LocalStore, accepts: usize) -> (DictationState, Scripted) {
        let script = Scripted(Rc::new(RefCell::new(Script {
            accepts,
            field: true,
            access: true,
            ..Script::default()
        })));
        let mut state = DictationState::with_backends(
            store,
            Box::new(StubCaptureSource::default()),
            Box::new(script.clone()),
            Box::new(script.clone()),
        );
        state.toggle();
        (state, script)
    }

    fn finish(state: &mut DictationState) {
        state.stop();
        state.tick();
    }

    #[test]
    fn utterances_are_typed_in_order_while_recording() {
        let (mut state, script) = recording(9);
        script.say("One two");
        state.tick();
        assert_eq!(script.typed(), ["One two"]);
        script.say("three");
        script.say("four");
        state.tick();
        assert_eq!(state.phase, Phase::Recording);
        assert_eq!(script.typed(), ["One two", "three", "four"]);
        assert_eq!(state.transcript, "One two three four");
    }

    #[test]
    fn stop_types_the_last_utterance() {
        let (mut state, script) = recording(9);
        script.say("One");
        state.tick();
        script.0.borrow_mut().last = Some("two".into());
        finish(&mut state);
        assert_eq!(state.phase, Phase::Inserted);
        assert_eq!(script.typed(), ["One", "two"]);
        assert_eq!(state.transcript, "One two");
        assert!(state.pending.is_empty());
    }

    #[test]
    fn a_failed_insert_keeps_earlier_words_and_holds_the_rest() {
        let (mut state, script) = recording(1);
        for words in ["One", "two"] {
            script.say(words);
            state.tick();
        }
        assert_eq!(state.destination, None);
        // The field would accept again, but words must not land after a gap.
        script.0.borrow_mut().accepts = 9;
        script.say("three");
        finish(&mut state);
        assert_eq!(state.phase, Phase::Review);
        assert_eq!(script.typed(), ["One"]);
        assert_eq!(script.0.borrow().attempts, 2);
        assert_eq!(state.pending, "two three");
        assert_eq!(state.transcript, "One two three");
    }

    #[test]
    fn cancelling_keeps_what_was_already_typed() {
        let (mut state, script) = recording(9);
        script.say("One");
        state.tick();
        script.say("two");
        state.cancel();
        state.tick();
        assert_eq!(state.phase, Phase::Idle);
        assert_eq!(script.typed(), ["One"]);
        assert!(state.transcript.is_empty());
    }

    #[test]
    fn a_read_error_keeps_the_typed_and_held_words() {
        let (mut state, script) = recording(1);
        script.say("One");
        script.say("two");
        script.0.borrow_mut().fails = Some(ReadFailure::Engine("bad read".into()));
        finish(&mut state);
        assert_eq!(state.phase, Phase::Problem("bad read".into()));
        assert_eq!(script.typed(), ["One"]);
        assert_eq!(state.pending, "two");
    }

    #[test]
    fn a_preview_types_nothing_and_holds_every_utterance() {
        let (mut state, script) = recording(9);
        state.cancel();
        state.preview_camera();
        script.say("One");
        state.tick();
        script.say("two");
        finish(&mut state);
        assert_eq!(state.phase, Phase::Review);
        assert!(script.typed().is_empty());
        assert_eq!(state.pending, "One two");
    }

    #[test]
    fn a_dictation_with_no_utterances_says_so() {
        let (mut state, _) = recording(9);
        finish(&mut state);
        assert_eq!(state.phase, Phase::Problem("No words recognized".into()));
    }

    #[test]
    fn recognizer_failures_map_to_the_swift_messages() {
        for (failure, message) in [
            (ReadFailure::NoMotion, "Face not visible"),
            (ReadFailure::NoWords, "No words recognized"),
            (ReadFailure::NoMatch, "No clear phrase match"),
            (ReadFailure::TooLong, "Try a shorter phrase"),
        ] {
            let (mut state, script) = recording(9);
            script.0.borrow_mut().fails = Some(failure.clone());
            finish(&mut state);
            assert_eq!(state.phase, Phase::Problem(message.into()), "{failure:?}");
        }
    }

    #[test]
    fn no_motion_with_a_preview_says_no_lip_movement() {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        let script = Scripted(Rc::new(RefCell::new(Script {
            accepts: 9,
            field: true,
            access: true,
            fails: Some(ReadFailure::NoMotion),
            ..Script::default()
        })));
        let mut capture = StubCaptureSource::default();
        capture.preview = Some(PreviewFrame {
            width: 1,
            height: 1,
            bgra: vec![0; 4],
        });
        let mut state = DictationState::with_backends(
            store,
            Box::new(capture),
            Box::new(script.clone()),
            Box::new(script.clone()),
        );
        state.toggle();
        assert!(state.pump_preview());
        finish(&mut state);
        assert_eq!(state.phase, Phase::Problem("No lip movement".into()));
    }

    #[test]
    fn an_empty_phrase_dictation_says_no_match() {
        let mut store = LocalStore::in_memory();
        store.data.completed_setup = true;
        store
            .data
            .set_phrases(Language::English, PhraseList::from_text("Hi there.", true));
        let (mut state, _) = recording_into(store, 9);
        finish(&mut state);
        assert_eq!(state.phase, Phase::Problem("No clear phrase match".into()));
    }

    #[test]
    fn settled_words_are_typed_before_the_utterance_ends() {
        let (mut state, script) = recording(9);
        script.hear("I have a");
        state.tick();
        assert!(script.typed().is_empty());
        assert_eq!(state.draft, "I have a");
        script.hear("I have a plan");
        state.tick();
        assert_eq!(script.typed(), ["I have"]);
        assert_eq!(state.transcript, "I have");
        assert_eq!(state.draft, "a plan");

        script.0.borrow_mut().last = Some("I have a plan for you".into());
        finish(&mut state);
        assert_eq!(state.phase, Phase::Inserted);
        assert_eq!(script.typed(), ["I have", "a plan for you"]);
        assert_eq!(state.transcript, "I have a plan for you");
        assert!(state.draft.is_empty());
    }

    #[test]
    fn the_next_utterance_starts_over() {
        let (mut state, script) = recording(9);
        script.hear("so it goes");
        script.hear("so it goes on");
        script.say("so it goes on");
        script.hear("so it");
        script.say("so it ends");
        state.tick();
        assert_eq!(script.typed(), ["so it", "goes on", "so it ends"]);
    }

    #[test]
    fn a_failed_partial_insert_holds_the_words_as_last_read() {
        let (mut state, script) = recording(0);
        script.hear("I need a");
        script.hear("I need a car");
        state.tick();
        assert!(state.pending.is_empty());
        assert!(state.transcript.is_empty());
        assert_eq!(state.draft, "I need a car");
        assert_eq!(state.destination, None);

        script.0.borrow_mut().accepts = 9;
        script.hear("I need a card for");
        script.say("I need a card for tomorrow");
        finish(&mut state);
        assert_eq!(state.phase, Phase::Review);
        assert_eq!(script.0.borrow().attempts, 1);
        assert_eq!(state.pending, "I need a card for tomorrow");
        assert_eq!(state.transcript, state.pending);
    }

    #[test]
    fn a_failure_after_typed_words_holds_only_the_rest() {
        let (mut state, script) = recording(1);
        script.hear("I have a");
        script.hear("I have a plan");
        script.say("I have a plan for you");
        finish(&mut state);
        assert_eq!(state.phase, Phase::Review);
        assert_eq!(script.typed(), ["I have"]);
        assert_eq!(state.pending, "a plan for you");
    }

    #[test]
    fn cancelling_mid_utterance_keeps_typed_words_and_forgets_the_rest() {
        let (mut state, script) = recording(9);
        script.hear("I have a");
        script.hear("I have a plan");
        state.tick();
        state.cancel();
        assert_eq!(script.typed(), ["I have"]);
        assert!(state.draft.is_empty());

        // Nothing of the cancelled utterance counts as already written.
        state.toggle();
        script.say("I have time");
        state.tick();
        assert_eq!(script.typed(), ["I have", "I have time"]);
    }

    fn temp_store(tag: &str) -> (std::path::PathBuf, LocalStore) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "comilla-state-hist-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = LocalStore::load_from(dir.join("prefs.json"));
        store.data.completed_setup = true;
        (dir, store)
    }

    fn dictate(state: &mut DictationState) {
        state.toggle();
        state.stop();
    }

    #[test]
    fn off_by_default_writes_no_history() {
        let (dir, store) = temp_store("off");
        let mut state = DictationState::new(store);
        dictate(&mut state);
        assert_eq!(state.phase, Phase::Inserted);
        assert!(!dir.join("history.jsonl").exists());
        assert!(!dir.join("profile.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_on_writes_model_output_only() {
        let (dir, mut store) = temp_store("on");
        store.data.history.record_enabled = true;
        let mut state = DictationState::new(store);
        dictate(&mut state);
        let history = crate::history::History::new(dir.clone());
        let entries = history.entries();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].corrections.is_empty());
        assert!(!entries[0].final_text.is_empty());
        assert!(entries[0].insert_ok);
        assert!(!dir.join("profile.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn history_records_the_bundle_id_and_model_version() {
        let (dir, mut store) = temp_store("meta");
        store.data.history.record_enabled = true;
        let mut state = DictationState::new(store);
        dictate(&mut state);
        let entry = only_entry(&dir);
        // The HUD shows the name; history keeps the bundle identifier only.
        assert_eq!(entry.destination_app.as_deref(), Some("com.example.notes"));
        assert_eq!(
            entry.model_version,
            format!("en-default@{}", env!("CARGO_PKG_VERSION"))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn secure_input_never_writes_history() {
        let (dir, mut store) = temp_store("secure");
        store.data.history.record_enabled = true;
        let mut state =
            DictationState::new(store).with_secure_input(|| true);
        dictate(&mut state);
        // Dictation itself still works; only the record is kept back.
        assert_eq!(state.phase, Phase::Inserted);
        assert!(!dir.join("history.jsonl").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn secure_input_switched_on_mid_dictation_drops_the_log() {
        let secure = Arc::new(AtomicBool::new(false));
        let probe = secure.clone();
        let (dir, mut store) = temp_store("secure-mid");
        store.data.history.record_enabled = true;
        let mut state = DictationState::new(store)
            .with_secure_input(move || probe.load(Ordering::Relaxed));
        state.toggle();
        secure.store(true, Ordering::Relaxed);
        state.stop();
        assert!(!dir.join("history.jsonl").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_first_insert_failure_kind_reaches_metrics() {
        for (outcome, kind) in [
            (Some(InsertOutcome::NoAccess), "no_access"),
            (Some(InsertOutcome::Rejected), "rejected"),
            (None, "no_field"),
        ] {
            let tag = format!("kind-{kind}");
            let (dir, mut store) = temp_store(&tag);
            store.data.history.record_enabled = true;
            let script = Scripted(Rc::new(RefCell::new(Script {
                accepts: 9,
                field: outcome.is_some(),
                access: true,
                failure: outcome,
                ..Script::default()
            })));
            let mut state = DictationState::with_backends(
                store,
                Box::new(StubCaptureSource::default()),
                Box::new(script.clone()),
                Box::new(script.clone()),
            );
            state.toggle();
            script.say("hello");
            finish(&mut state);
            let metrics = crate::history::History::new(dir.clone()).metrics();
            assert_eq!(metrics.insert_failures.get(kind), Some(&1), "{kind}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn the_access_poll_refreshes_until_the_grant() {
        let (mut state, script) = recording(9);
        state.cancel();
        script.0.borrow_mut().access = false;
        state.watch_access(PrivacyPane::Accessibility);
        // The first tick is inside the one-second cadence: nothing refreshes.
        assert!(!state.tick_access_poll());
        state.access_poll.as_mut().unwrap().last =
            Instant::now() - Duration::from_secs(2);
        assert!(state.tick_access_poll());
        assert!(state.access_poll.is_some(), "still waiting for the grant");
        assert!(!state.has_access);

        script.0.borrow_mut().access = true;
        state.access_poll.as_mut().unwrap().last =
            Instant::now() - Duration::from_secs(2);
        assert!(state.tick_access_poll());
        assert!(state.access_poll.is_none());
        assert!(state.has_access);
    }

    /// "the plan" typed, then a second "the plan" the field refused.
    fn held_with_history(tag: &str, record: bool) -> (std::path::PathBuf, DictationState, Scripted) {
        let (dir, mut store) = temp_store(tag);
        store.data.history.record_enabled = record;
        let (mut state, script) = recording_into(store, 1);
        script.say("the plan");
        script.say("the plan");
        finish(&mut state);
        assert_eq!(state.phase, Phase::Review);
        assert_eq!(state.pending, "the plan");
        script.0.borrow_mut().accepts = 9;
        (dir, state, script)
    }

    fn only_entry(dir: &std::path::Path) -> HistoryEntry {
        let mut entries = crate::history::History::new(dir.into()).entries();
        assert_eq!(entries.len(), 1);
        entries.remove(0)
    }

    #[test]
    fn editing_then_inserting_records_a_correction() {
        let (dir, mut state, script) = held_with_history("edit", true);
        state.revise_pending("a plan");
        state.insert_pending();

        assert_eq!(state.phase, Phase::Inserted);
        assert_eq!(script.typed(), ["the plan", "a plan"]);
        // Only the held words change, not the same words typed earlier.
        assert_eq!(state.transcript, "the plan a plan");
        assert!(!state.holding_for_insert() && state.pending.is_empty());
        let entry = only_entry(&dir);
        assert!(entry.insert_ok);
        assert_eq!(
            entry.corrections,
            [crate::history::Correction {
                from: "the plan".into(),
                to: "a plan".into(),
            }]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inserting_unedited_words_records_no_correction() {
        let (dir, mut state, _) = held_with_history("same", true);
        state.revise_pending("a plan");
        state.revise_pending("the plan");
        state.insert_pending();

        assert_eq!(state.transcript, "the plan the plan");
        let entry = only_entry(&dir);
        assert!(entry.insert_ok && entry.corrections.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clearing_edited_words_records_no_correction() {
        let (dir, mut state, script) = held_with_history("clear", true);
        state.revise_pending("a plan");
        state.clear();
        state.insert_pending();

        assert_eq!(state.phase, Phase::Idle);
        assert!(!state.holding_for_insert());
        assert_eq!(script.typed(), ["the plan"]);
        let entry = only_entry(&dir);
        assert!(!entry.insert_ok && entry.corrections.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn history_off_keeps_no_correction() {
        let (dir, mut state, script) = held_with_history("edit-off", false);
        state.revise_pending("a plan");
        state.insert_pending();

        assert_eq!(script.typed(), ["the plan", "a plan"]);
        assert!(!dir.join("history.jsonl").exists());
        assert!(!dir.join("metrics.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_emptied_edit_stays_held_until_cleared() {
        let (mut state, script) = recording(0);
        script.say("hello");
        finish(&mut state);
        state.revise_pending("  ");

        assert!(state.holding_for_insert());
        assert_eq!(state.primary_action(), PrimaryAction::Insert);
        assert!(!state.perform_primary(false), "the window stays up");
        state.insert_pending();
        state.preview_camera();
        assert_eq!(state.phase, Phase::Review);
        assert_eq!(script.0.borrow().attempts, 1);
    }

    #[test]
    fn a_refused_retry_keeps_the_edit_and_the_original() {
        let (dir, mut state, script) = held_with_history("retry", true);
        script.0.borrow_mut().accepts = 1;
        state.revise_pending("a plan");
        state.insert_pending();
        assert_eq!(state.phase, Phase::Problem("Choose an editable field".into()));
        assert_eq!(state.pending, "a plan");
        assert_eq!(state.transcript, "the plan the plan");

        state.revise_pending("one plan");
        script.0.borrow_mut().accepts = 9;
        state.insert_pending();
        assert_eq!(
            only_entry(&dir).corrections,
            [crate::history::Correction {
                from: "the plan".into(),
                to: "one plan".into(),
            }]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn words_cannot_be_revised_unless_held() {
        let (mut state, _) = recording(9);
        state.revise_pending("anything");
        assert!(state.pending.is_empty() && !state.holding_for_insert());
    }

    #[test]
    fn learn_off_is_an_empty_bonus() {
        let (dir, mut store) = temp_store("learn-off");
        store.data.history.record_enabled = true;
        store.data.history.learn_enabled = false;
        let mut state = DictationState::new(store);
        assert!(state.decode_bonus().is_empty());
        dictate(&mut state);
        assert!(!dir.join("profile.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reset_clears_history_and_profile() {
        let (dir, mut store) = temp_store("reset");
        store.data.history.record_enabled = true;
        store.data.history.learn_enabled = true;
        let mut state = DictationState::new(store);
        dictate(&mut state);
        let history = crate::history::History::new(dir.clone());
        let _ = crate::personalization::profile(&history, &state.store);
        assert!(history.profile_path().exists());
        assert!(!history.entries().is_empty());
        state.store.reset_history().unwrap();
        assert!(!history.profile_path().exists());
        assert!(history.entries().is_empty());
        assert!(state.store.data.history.record_enabled);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
