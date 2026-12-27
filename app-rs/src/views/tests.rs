//! Headless view tests: real layout and paint on gpui's test platform, no screen.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpui_kit as gpui;
use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::{
    Entity, Modifiers, ScrollDelta, ScrollEvent, TestAppContext, VisualTestContext, point, px,
};

use crate::backends::{
    CameraAccess, CaptureSource, InsertOutcome, MouthFrameMeta, PreviewFrame, StubCaptureSource,
    StubModelDownloader, StubRecognizer, StubTextInserter,
};
use crate::history::{Correction, Entry, History};
use crate::models::ModelFiles;
use crate::state::{DictationState, Phase, SetupStep};
use crate::store::LocalStore;
use crate::theme::{Palette, SHEET_SAFE_TOP, palette};
use crate::views::dashboard::DashboardView;
use crate::views::hud::HudView;

fn open<'a>(
    cx: &'a mut TestAppContext,
    state: DictationState,
) -> (
    Entity<DictationState>,
    Entity<DashboardView>,
    &'a mut VisualTestContext,
) {
    cx.update(gpui_kit::component::init);
    let state = cx.update(|cx| gpui_kit::AppContext::new(cx, |_| state));
    let shared = state.clone();
    let (view, cx) =
        cx.add_window_view(move |_, cx| DashboardView::new(shared, |_| {}, |_| {}, cx));
    (state, view, cx)
}

fn ready() -> DictationState {
    let mut store = LocalStore::in_memory();
    store.data.completed_setup = true;
    DictationState::new(store)
}

fn redraw(cx: &mut VisualTestContext) {
    cx.update(|window, _| window.refresh());
    cx.run_until_parked();
}

#[gpui::test]
fn every_surface_draws_in_both_appearances(cx: &mut TestAppContext) {
    let (state, view, cx) = open(cx, ready());
    for (mode, expected) in [
        (ThemeMode::Light, Palette::LIGHT),
        (ThemeMode::Dark, Palette::DARK),
    ] {
        cx.update(|window, cx| Theme::change(mode, Some(window), cx));
        cx.update(|_, cx| assert_eq!(palette(cx), expected));
        redraw(cx);

        for step in [
            SetupStep::Camera,
            SetupStep::Typing,
            SetupStep::Repair,
            SetupStep::Practice,
        ] {
            state.update(cx, |st, _| st.setup = Some(step));
            redraw(cx);
        }
        state.update(cx, |st, _| st.finish_setup());

        cx.update(|window, cx| view.update(cx, |v, cx| v.open_settings(window, cx)));
        redraw(cx);
        state.update(cx, |st, _| st.close_sheet());
        cx.update(|window, cx| view.update(cx, |v, cx| v.open_phrases(window, cx)));
        redraw(cx);
        state.update(cx, |st, _| st.close_sheet());

        state.update(cx, |st, _| st.toggle());
        redraw(cx);
        state.update(cx, |st, _| st.stop());
        redraw(cx);
        state.update(cx, |st, _| st.simulate_pending_review());
        redraw(cx);
        state.update(cx, |st, _| st.clear());
    }

    let shared = state.clone();
    let (_, cx) = cx.add_window_view(move |_, _| HudView::new(shared, |_| {}));
    state.update(cx, |st, _| st.toggle());
    redraw(cx);
}

#[gpui::test]
fn model_setup_follows_the_keyboard(cx: &mut TestAppContext) {
    let dir = std::env::temp_dir().join(format!("comilla-view-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let missing = ready().with_models(
        ModelFiles::new(&dir),
        Box::new(StubModelDownloader::default()),
    );
    let (state, view, cx) = open(cx, missing);
    cx.update(|window, cx| view.update(cx, |v, cx| v.focus_model_setup(window, cx)));
    redraw(cx);

    let stage = |cx: &mut VisualTestContext| {
        state.read_with(cx, |st, _| st.model_setup.as_ref().and_then(|s| s.stage))
    };
    cx.simulate_keystrokes("enter");
    assert!(stage(cx).is_some());
    redraw(cx);
    cx.simulate_keystrokes("escape");
    assert!(stage(cx).is_none());
}

/// A camera with pictures, counting how often it is on.
struct PictureCamera {
    access: CameraAccess,
    on: Rc<Cell<bool>>,
    lost: Rc<Cell<bool>>,
}

impl CaptureSource for PictureCamera {
    fn access_status(&self) -> CameraAccess {
        self.access
    }

    fn request_access(&mut self) -> CameraAccess {
        self.access
    }

    fn start(&mut self) -> Result<(), String> {
        self.on.set(true);
        Ok(())
    }

    fn stop(&mut self) {
        self.on.set(false);
    }

    fn next_frame(&mut self) -> Option<MouthFrameMeta> {
        self.lost.get().then(|| MouthFrameMeta {
            tracking_lost: true,
            ..Default::default()
        })
    }

    fn preview_frame(&mut self) -> Option<PreviewFrame> {
        (self.on.get() && !self.lost.get()).then(|| PreviewFrame {
            width: 2,
            height: 1,
            bgra: vec![255; 8],
        })
    }
}

fn with_camera(access: CameraAccess) -> (DictationState, Rc<Cell<bool>>) {
    let (state, on, _) = with_face(access);
    (state, on)
}

/// Also gives the switch that takes the face away.
fn with_face(access: CameraAccess) -> (DictationState, Rc<Cell<bool>>, Rc<Cell<bool>>) {
    let mut store = LocalStore::in_memory();
    store.data.completed_setup = true;
    let on = Rc::new(Cell::new(false));
    let lost = Rc::new(Cell::new(false));
    let camera = PictureCamera {
        access,
        on: on.clone(),
        lost: lost.clone(),
    };
    let state = DictationState::with_backends(
        store,
        Box::new(camera),
        Box::new(StubRecognizer::default()),
        Box::new(StubTextInserter::default()),
    );
    (state, on, lost)
}

/// What the shell does on each turn of its loop, then a paint.
fn pump(state: &Entity<DictationState>, window_visible: bool, cx: &mut VisualTestContext) {
    state.update(cx, |st, cx| {
        st.sync_setup_preview(window_visible);
        st.tick();
        for image in st.take_retired_previews() {
            cx.drop_image(image, None);
        }
        cx.notify();
    });
    redraw(cx);
}

fn shows_preview(cx: &mut VisualTestContext) -> bool {
    cx.debug_bounds("camera-preview").is_some()
}

#[gpui::test]
fn the_setup_camera_step_previews_only_while_on_screen(cx: &mut TestAppContext) {
    let (state, on) = with_camera(CameraAccess::Authorized);
    let (state, _, cx) = open(cx, state);
    pump(&state, true, cx);
    assert!(!on.get() && !shows_preview(cx), "nothing before setup");

    state.update(cx, |st, _| st.show_setup(SetupStep::Camera));
    pump(&state, true, cx);
    pump(&state, true, cx);
    assert!(on.get() && shows_preview(cx));

    // Window hidden.
    pump(&state, false, cx);
    assert!(!on.get() && !shows_preview(cx));
    pump(&state, true, cx);
    assert!(on.get() && shows_preview(cx));

    // Next step.
    state.update(cx, |st, _| st.setup = Some(SetupStep::Typing));
    pump(&state, true, cx);
    assert!(!on.get() && !shows_preview(cx));
    state.read_with(cx, |st, _| assert!(st.preview.is_none()));
}

#[gpui::test]
fn an_unauthorized_camera_keeps_the_placeholder(cx: &mut TestAppContext) {
    for access in [CameraAccess::NotDetermined, CameraAccess::Denied] {
        let (state, on) = with_camera(access);
        let (state, _, cx) = open(cx, state);
        state.update(cx, |st, _| st.show_setup(SetupStep::Camera));
        pump(&state, true, cx);
        assert!(!on.get() && !shows_preview(cx), "{access:?}");
    }
}

#[gpui::test]
fn recording_previews_and_stopping_hides_it(cx: &mut TestAppContext) {
    let (state, on) = with_camera(CameraAccess::Authorized);
    let (state, _, cx) = open(cx, state);
    let hud_state = state.clone();

    for end in [
        DictationState::stop as fn(&mut DictationState),
        DictationState::cancel,
    ] {
        state.update(cx, |st, _| st.toggle());
        pump(&state, true, cx);
        state.read_with(cx, |st, _| assert_eq!(st.phase, Phase::Recording));
        assert!(on.get() && shows_preview(cx));

        state.update(cx, |st, _| end(st));
        pump(&state, true, cx);
        assert!(!on.get() && !shows_preview(cx));
        state.read_with(cx, |st, _| assert!(st.preview.is_none()));
    }

    let (_, cx) = cx.add_window_view(move |_, _| HudView::new(hud_state, |_| {}));
    state.update(cx, |st, _| st.toggle());
    pump(&state, false, cx);
    assert!(shows_preview(cx), "the floating bar");
    state.update(cx, |st, _| st.cancel());
    pump(&state, false, cx);
    assert!(!shows_preview(cx));
}

#[gpui::test]
fn a_lost_face_hides_the_preview(cx: &mut TestAppContext) {
    let (state, _, lost) = with_face(CameraAccess::Authorized);
    let (state, _, cx) = open(cx, state);
    state.update(cx, |st, _| st.toggle());
    pump(&state, true, cx);
    assert!(shows_preview(cx));
    state.update(cx, |st, _| {
        assert!(st.pump_preview(), "picked up between ticks")
    });

    lost.set(true);
    pump(&state, true, cx);
    assert!(!shows_preview(cx));
    state.read_with(cx, |st, _| assert_eq!(st.status(), "Face the camera"));

    lost.set(false);
    state.update(cx, |st, _| assert!(st.pump_preview()));
    state.update(cx, |st, _| st.cancel());
    state.update(cx, |st, _| assert!(!st.pump_preview(), "not once stopped"));
}

#[gpui::test]
fn settings_history_toggles_redraw(cx: &mut TestAppContext) {
    let (state, view, cx) = open(cx, ready());
    cx.update(|window, cx| view.update(cx, |v, cx| v.open_settings(window, cx)));
    redraw(cx);
    state.update(cx, |st, _| st.set_record_history(true));
    redraw(cx);
    state.update(cx, |st, _| st.set_learn_history(true));
    redraw(cx);
    state.update(cx, |st, _| st.set_learn_history(false));
    redraw(cx);
    state.read_with(cx, |st, _| {
        assert!(st.store.data.history.record_enabled);
        assert!(!st.store.data.history.learn_enabled);
    });
}

#[gpui::test]
fn settings_sheet_keeps_done_below_the_traffic_lights(cx: &mut TestAppContext) {
    let (_, view, cx) = open(cx, ready());
    cx.update(|window, cx| view.update(cx, |v, cx| v.open_settings(window, cx)));
    redraw(cx);
    let card = cx.debug_bounds("settings-card").expect("settings-card");
    let footer = cx.debug_bounds("settings-footer").expect("settings-footer");
    let body = cx.debug_bounds("settings-body").expect("settings-body");
    let card_top = f32::from(card.origin.y);
    assert!(
        card_top >= SHEET_SAFE_TOP - 0.5,
        "card top {card_top} under the traffic-light inset"
    );
    assert!(footer.origin.y > body.origin.y);
    let before = footer.origin.y;
    cx.simulate_event(ScrollEvent {
        position: body.center(),
        delta: ScrollDelta::Pixels(point(px(0.), px(-240.))),
        ..Default::default()
    });
    redraw(cx);
    let after = cx.debug_bounds("settings-footer").expect("settings-footer");
    assert_eq!(after.origin.y, before, "Done scrolled with the body");
}

#[gpui::test]
fn phrases_sheet_keeps_save_in_the_footer(cx: &mut TestAppContext) {
    let (_, view, cx) = open(cx, ready());
    cx.update(|window, cx| view.update(cx, |v, cx| v.open_phrases(window, cx)));
    redraw(cx);
    let card = cx.debug_bounds("phrases-card").expect("phrases-card");
    assert!(f32::from(card.origin.y) >= SHEET_SAFE_TOP - 0.5);
    let footer = cx.debug_bounds("phrases-footer").expect("phrases-footer");
    let save = cx.debug_bounds("phr-save").expect("phr-save");
    assert!(save.origin.y >= footer.origin.y);
}

#[gpui::test]
fn setup_keeps_cta_when_the_body_scrolls(cx: &mut TestAppContext) {
    let (state, _, cx) = open(cx, ready());
    state.update(cx, |st, _| st.show_setup(SetupStep::Camera));
    redraw(cx);
    let body = cx.debug_bounds("setup-body").expect("setup-body");
    let cta = cx.debug_bounds("setup-cta").expect("setup-cta");
    assert!(cta.origin.y > body.origin.y);
    let before = cta.origin.y;
    cx.simulate_event(ScrollEvent {
        position: body.center(),
        delta: ScrollDelta::Pixels(point(px(0.), px(-240.))),
        ..Default::default()
    });
    redraw(cx);
    let after = cx.debug_bounds("setup-cta").expect("setup-cta");
    assert_eq!(after.origin.y, before, "setup CTA scrolled with the body");
}

#[gpui::test]
fn model_setup_keeps_cta_below_the_body(cx: &mut TestAppContext) {
    let dir = std::env::temp_dir().join(format!("comilla-model-cta-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let missing = ready().with_models(
        ModelFiles::new(&dir),
        Box::new(StubModelDownloader::default()),
    );
    let (_, view, cx) = open(cx, missing);
    cx.update(|window, cx| view.update(cx, |v, cx| v.focus_model_setup(window, cx)));
    redraw(cx);
    let body = cx
        .debug_bounds("model-setup-body")
        .expect("model-setup-body");
    let cta = cx.debug_bounds("model-cta").expect("model-cta");
    assert!(cta.origin.y > body.origin.y);
}

/// Settings open on a store that holds files, with one dictation recorded.
fn exporting<'a>(
    cx: &'a mut TestAppContext,
    tag: &str,
    record: bool,
) -> (PathBuf, Entity<DictationState>, &'a mut VisualTestContext) {
    let dir = std::env::temp_dir().join(format!("comilla-settings-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut store = LocalStore::load_from(dir.join("prefs.json"));
    store.data.completed_setup = true;
    store.data.history.record_enabled = record;
    History::new(dir.clone()).record(
        true,
        Entry {
            id: "A".into(),
            ts: "2026-12-22T12:00:00Z".into(),
            language: "en".into(),
            model_version: "en-default@test".into(),
            draft_text: "hello".into(),
            final_text: "hello".into(),
            corrections: Vec::new(),
            destination_app: None,
            latency_ms: 1,
            insert_ok: true,
        },
        1,
        1,
        None,
    );
    let (state, view, cx) = open(cx, DictationState::new(store));
    cx.update(|window, cx| view.update(cx, |v, cx| v.open_settings(window, cx)));
    redraw(cx);
    // History lives in the scrolling body; the Done footer stays put.
    let body = cx.debug_bounds("settings-body").expect("settings-body");
    cx.simulate_event(ScrollEvent {
        position: body.center(),
        delta: ScrollDelta::Pixels(point(px(0.), px(-200.))),
        ..Default::default()
    });
    redraw(cx);
    (dir, state, cx)
}

#[gpui::test]
fn settings_export_writes_into_the_picked_folder(cx: &mut TestAppContext) {
    let (dir, _, cx) = exporting(cx, "export", true);
    let out = dir.join("picked");

    // Cancelling the panel is silent.
    click("set-export-btn", cx);
    click("set-export-choose", cx);
    assert!(cx.did_prompt_for_paths());
    cx.simulate_path_prompt_response(|_| None);
    redraw(cx);
    assert!(cx.debug_bounds("set-export-status").is_none());

    click("set-export-btn", cx);
    click("set-export-choose", cx);
    cx.simulate_path_prompt_response(|options| {
        assert!(options.directories && !options.files && !options.multiple);
        Some(vec![out.clone()])
    });
    redraw(cx);
    assert!(out.join("Comilla Dataset/manifest.json").is_file());
    assert!(cx.debug_bounds("set-export-status").is_some());
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn settings_export_is_disabled_while_history_is_off(cx: &mut TestAppContext) {
    let (dir, state, cx) = exporting(cx, "export-off", false);
    assert!(cx.debug_bounds("set-export-btn").is_none());
    click("set-export-off", cx);
    assert!(!cx.did_prompt_for_paths());
    state.read_with(cx, |st, _| {
        let out = dir.join("picked");
        assert!(st.store.export_dataset(&out).contains("Record history"));
        assert!(!out.exists());
    });
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn turning_history_off_while_the_panel_is_open_exports_nothing(cx: &mut TestAppContext) {
    let (dir, state, cx) = exporting(cx, "export-race", true);
    let out = dir.join("picked");
    click("set-export-btn", cx);
    click("set-export-choose", cx);
    state.update(cx, |st, _| st.set_record_history(false));
    cx.simulate_path_prompt_response(|_| Some(vec![out.clone()]));
    redraw(cx);
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A window showing words the field refused, with history on or off.
fn reviewing<'a>(
    cx: &'a mut TestAppContext,
    tag: &str,
    record: bool,
) -> (
    PathBuf,
    Entity<DictationState>,
    Entity<DashboardView>,
    &'a mut VisualTestContext,
) {
    let dir = std::env::temp_dir().join(format!("comilla-review-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut store = LocalStore::load_from(dir.join("prefs.json"));
    store.data.completed_setup = true;
    store.data.history.record_enabled = record;
    let mut refusing = StubTextInserter::default();
    refusing.next_outcome = InsertOutcome::NoField;
    let state = DictationState::with_backends(
        store,
        Box::new(StubCaptureSource::default()),
        Box::new(StubRecognizer::default()),
        Box::new(refusing),
    );
    let (state, view, cx) = open(cx, state);
    state.update(cx, |st, cx| {
        st.toggle();
        st.stop();
        st.inserter = Box::new(StubTextInserter::default());
        cx.notify();
    });
    redraw(cx);
    state.read_with(cx, |st, _| assert_eq!(st.phase, Phase::Review));
    (dir, state, view, cx)
}

fn click(selector: &'static str, cx: &mut VisualTestContext) {
    let bounds = cx.debug_bounds(selector).expect(selector);
    cx.simulate_click(bounds.center(), Modifiers::none());
    redraw(cx);
}

/// Replaces everything in the editor by typing, as the user would.
fn retype(text: &str, cx: &mut VisualTestContext) {
    click("review-editor", cx);
    cx.simulate_keystrokes("secondary-a");
    cx.simulate_input(text);
    redraw(cx);
}

fn insert(state: &Entity<DictationState>, cx: &mut VisualTestContext) {
    state.update(cx, |st, cx| {
        st.perform_primary(true);
        cx.notify();
    });
    redraw(cx);
}

fn entry(dir: &Path) -> Entry {
    History::new(dir.into())
        .entries()
        .pop()
        .expect("a history entry")
}

#[gpui::test]
fn typing_in_the_review_editor_then_inserting_records_the_correction(cx: &mut TestAppContext) {
    let (dir, state, view, cx) = reviewing(cx, "edit", true);
    let held = state.read_with(cx, |st, _| st.pending.clone());

    retype("send it on Monday", cx);
    state.read_with(cx, |st, _| assert_eq!(st.pending, "send it on Monday"));
    insert(&state, cx);

    state.read_with(cx, |st, _| {
        assert_eq!(st.phase, Phase::Inserted);
        assert_eq!(st.transcript, "send it on Monday");
    });
    assert!(cx.debug_bounds("review-editor").is_none());
    view.read_with(cx, |v, _| assert!(v.review_editor.is_none()));
    assert_eq!(
        entry(&dir).corrections,
        [Correction {
            from: held,
            to: "send it on Monday".into(),
        }]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn inserting_from_the_review_editor_untouched_records_nothing_new(cx: &mut TestAppContext) {
    let (dir, state, _, cx) = reviewing(cx, "same", true);
    click("review-editor", cx);
    insert(&state, cx);
    let entry = entry(&dir);
    assert!(entry.insert_ok && entry.corrections.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn clear_discards_the_edit_without_a_correction(cx: &mut TestAppContext) {
    let (dir, state, _, cx) = reviewing(cx, "clear", true);
    retype("never mind", cx);
    click("vf-clear", cx);

    state.read_with(cx, |st, _| {
        assert_eq!(st.phase, Phase::Idle);
        assert!(!st.holding_for_insert());
    });
    assert!(cx.debug_bounds("review-editor").is_none());
    let entry = entry(&dir);
    assert!(!entry.insert_ok && entry.corrections.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn editing_with_history_off_writes_nothing(cx: &mut TestAppContext) {
    let (dir, state, _, cx) = reviewing(cx, "off", false);
    retype("send it on Monday", cx);
    insert(&state, cx);
    state.read_with(cx, |st, _| assert_eq!(st.phase, Phase::Inserted));
    assert!(!dir.join("history.jsonl").exists());
    assert!(!dir.join("metrics.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn the_editor_shows_each_new_hold(cx: &mut TestAppContext) {
    let (dir, state, view, cx) = reviewing(cx, "again", false);
    retype("an edit", cx);
    state.update(cx, |st, cx| {
        st.simulate_pending_review();
        cx.notify();
    });
    redraw(cx);
    let pending = state.read_with(cx, |st, _| st.pending.clone());
    view.read_with(cx, |v, cx| {
        let (editor, _) = v.review_editor.as_ref().expect("an editor");
        assert_eq!(editor.read(cx).value(), pending);
    });
    let _ = std::fs::remove_dir_all(&dir);
}
