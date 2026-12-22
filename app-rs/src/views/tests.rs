//! Headless view tests: real layout and paint on gpui's test platform, no screen.

use std::cell::Cell;
use std::rc::Rc;

use gpui_kit as gpui;
use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::{Entity, TestAppContext, VisualTestContext};

use crate::backends::{
    CameraAccess, CaptureSource, MouthFrameMeta, PreviewFrame, StubModelDownloader,
    StubRecognizer, StubTextInserter,
};
use crate::models::ModelFiles;
use crate::state::{DictationState, Phase, SetupStep};
use crate::store::LocalStore;
use crate::theme::{Palette, palette};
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
        None
    }

    fn preview_frame(&mut self) -> Option<PreviewFrame> {
        self.on.get().then(|| PreviewFrame {
            width: 2,
            height: 1,
            bgra: vec![255; 8],
        })
    }
}

fn with_camera(access: CameraAccess) -> (DictationState, Rc<Cell<bool>>) {
    let mut store = LocalStore::in_memory();
    store.data.completed_setup = true;
    let on = Rc::new(Cell::new(false));
    let camera = PictureCamera {
        access,
        on: on.clone(),
    };
    let state = DictationState::with_backends(
        store,
        Box::new(camera),
        Box::new(StubRecognizer::default()),
        Box::new(StubTextInserter::default()),
    );
    (state, on)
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

    for end in [DictationState::stop as fn(&mut DictationState), DictationState::cancel] {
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
