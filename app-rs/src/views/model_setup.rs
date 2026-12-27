//! First-run model download, after `Sources/Comilla/ModelSetup.swift` and
//! `docs/design/mockups/model-setup.html`.

use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    AnyElement, Context, FocusHandle, FontWeight, InteractiveElement, IntoElement, KeyDownEvent,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, div, px, relative, rgb,
};

use crate::models::{MODEL_TERMS_URL, ModelSetup};
use crate::theme::{GRAPHITE, LEMON, VERMILION, comilla_mark, dot_grid, icons, palette, ui_icon};
use crate::views::dashboard::DashboardView;

pub fn render_model_setup(
    setup: &ModelSetup,
    focus: &FocusHandle,
    cx: &mut Context<DashboardView>,
) -> AnyElement {
    let p = palette(cx);
    let downloading = setup.stage.is_some();

    let progress = div()
        .w(px(288.0))
        .mt(px(16.0))
        .flex()
        .items_center()
        .gap(px(10.0))
        .child(
            div()
                .flex_1()
                .h(px(6.0))
                .rounded(px(3.0))
                .overflow_hidden()
                .bg(p.tint(0x1a))
                .child(
                    div()
                        .h_full()
                        .w(relative(f32::from(setup.percent) / 100.0))
                        .rounded(px(3.0))
                        .bg(rgb(p.text)),
                ),
        )
        .child(
            div()
                .w(px(42.0))
                .flex()
                .justify_end()
                .text_size(px(13.0))
                .child(format!("{}%", setup.percent)),
        );

    div()
        .id("model-setup")
        .track_focus(focus)
        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
            // Return is the default button; Escape only cancels a running download.
            let key = event.keystroke.key.as_str();
            this.state.update(cx, |st, cx| {
                match key {
                    "enter" if st.model_setup.as_ref().is_some_and(|s| s.stage.is_none()) => {
                        st.toggle_model_download();
                    }
                    "escape" => st.cancel_model_download(),
                    _ => return,
                }
                cx.notify();
            });
        }))
        .flex_1()
        .flex()
        .flex_col()
        .min_h_0()
        .items_center()
        .text_center()
        .child(
            div()
                .id("model-setup-body")
                .debug_selector(|| "model-setup-body".into())
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .w_full()
                .flex()
                .flex_col()
                .items_center()
                .child(
                    div()
                        .relative()
                        .w_full()
                        .h(px(154.0))
                        .rounded(px(22.0))
                        .overflow_hidden()
                        .mb(px(12.0))
                        .bg(rgb(if p.dark { GRAPHITE } else { LEMON }))
                        .child(dot_grid(!p.dark))
                        .child(
                            div()
                                .relative()
                                .size_full()
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(comilla_mark(82.0, if p.dark { LEMON } else { VERMILION })),
                        ),
                )
                .child(
                    div()
                        .mb(px(8.0))
                        .text_size(px(24.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(setup.title()),
                )
                .child(
                    div()
                        .max_w(px(332.0))
                        .text_size(px(14.0))
                        .line_height(px(21.7))
                        .text_color(p.text_alpha(0xd1))
                        .child(SharedString::from(setup.detail().to_string())),
                )
                .when(!downloading, |el| {
                    el.child(
                        div()
                            .id("model-terms")
                            .mt(px(12.0))
                            .text_size(px(13.0))
                            .underline()
                            .cursor_pointer()
                            .on_click(cx.listener(|_, _, _, cx| cx.open_url(MODEL_TERMS_URL)))
                            .child("Model terms for research and private study"),
                    )
                })
                .when(downloading, |el| el.child(progress)),
        )
        .child(
            div()
                .id("model-cta")
                .debug_selector(|| "model-cta".into())
                .flex_shrink_0()
                .w_full()
                .h(px(46.0))
                .rounded(px(23.0))
                .bg(rgb(p.pill_bg))
                .text_color(rgb(p.pill_fg))
                .text_size(px(14.0))
                .font_weight(FontWeight::SEMIBOLD)
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .hover(|d| d.opacity(0.92))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.state.update(cx, |st, cx| {
                        st.toggle_model_download();
                        cx.notify();
                    });
                }))
                .child(setup.action_title()),
        )
        .child(
            div()
                .flex_shrink_0()
                .h(px(36.0))
                .flex()
                .items_center()
                .justify_center()
                .gap(px(6.0))
                .text_size(px(12.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(rgb(p.muted))
                .child(ui_icon(icons::VIDEO_OFF, 13.0, p.muted))
                .child("Camera off"),
        )
        .into_any_element()
}
