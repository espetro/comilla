//! Headless view tests: real layout and paint on gpui's test platform, no screen.

use gpui_kit as gpui;
use gpui_kit::component::{Theme, ThemeMode};
use gpui_kit::{Entity, TestAppContext, VisualTestContext};

use crate::backends::StubModelDownloader;
use crate::models::ModelFiles;
use crate::state::{DictationState, SetupStep};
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
