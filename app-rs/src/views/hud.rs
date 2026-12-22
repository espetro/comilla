use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    AnyElement, App, Context, Entity, FontWeight, InteractiveElement, IntoElement, ParentElement,
    Render, SharedString, StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};

use crate::state::{DictationState, Phase, SetupStep, format_duration};
use crate::theme::{CORAL, GRAPHITE, LEMON, WHITE, comilla_mark, icons, ui_icon};
use crate::views::dashboard::{render_camera_preview, render_stub_camera_preview};

pub const HUD_WIDTH: f32 = 350.0;
pub const HUD_HEIGHT: f32 = 90.0;

pub struct HudView {
    state: Entity<DictationState>,
    on_open_main: Box<dyn Fn(&mut App)>,
}

impl HudView {
    pub fn new(state: Entity<DictationState>, on_open_main: impl Fn(&mut App) + 'static) -> Self {
        Self {
            state,
            on_open_main: Box::new(on_open_main),
        }
    }
}

impl Render for HudView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let s = self.state.read(cx);
        let phase = s.phase.clone();
        let active = phase.is_active();
        let has_preview = s.has_preview_frame;
        let preview = s.preview.clone();
        let has_pending = s.holding_for_insert();
        let has_access = s.has_access;
        let camera_blocked = s.camera_blocked();
        let seconds = s.seconds;

        let title = if phase == Phase::Recording && has_preview {
            s.destination.clone().unwrap_or_else(|| s.status())
        } else {
            s.status()
        };

        let detail = match phase {
            Phase::Waiting => "Click a field, then start".to_string(),
            Phase::Inserted => s
                .destination
                .clone()
                .unwrap_or_else(|| s.language().title().to_string()),
            Phase::Recording if s.destination.is_none() && !s.preview_only => {
                if has_access {
                    "Stop, then choose a field".to_string()
                } else {
                    "Typing needs Accessibility".to_string()
                }
            }
            Phase::Recording if !s.draft.is_empty() => format!("…{}", s.draft),
            Phase::Recording if !has_preview => "Keep one face in view".to_string(),
            Phase::Review => {
                if has_access {
                    "Click a field, then insert".to_string()
                } else {
                    "Enable direct typing".to_string()
                }
            }
            _ => {
                if s.phrases().enabled {
                    "Saved phrases".to_string()
                } else if s.word_count() > 0 {
                    s.word_count_label()
                } else {
                    s.language().title().to_string()
                }
            }
        };

        let avatar: AnyElement = if let Some(image) = preview.filter(|_| phase == Phase::Recording)
        {
            render_camera_preview(image, 36.0, 36.0, 18.0).into_any_element()
        } else if has_preview && phase == Phase::Recording {
            render_stub_camera_preview(36.0, 36.0, 18.0).into_any_element()
        } else if matches!(phase, Phase::Starting | Phase::Reading) {
            div()
                .w(px(36.0))
                .h(px(36.0))
                .rounded_full()
                .bg(rgba(0xffffff1a))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .w(px(14.0))
                        .h(px(14.0))
                        .rounded_full()
                        .border_2()
                        .border_color(rgb(LEMON)),
                )
                .into_any_element()
        } else {
            div()
                .w(px(36.0))
                .h(px(36.0))
                .rounded_full()
                .bg(rgb(LEMON))
                .flex()
                .items_center()
                .justify_center()
                .child(comilla_mark(22.0, GRAPHITE))
                .into_any_element()
        };

        let trailing_action: AnyElement = if phase == Phase::Recording {
            div()
                .flex()
                .items_center()
                .gap(px(9.0))
                .child(
                    div()
                        .text_size(px(12.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgba(0xffffffcc))
                        .child(format_duration(seconds)),
                )
                .child(
                    div()
                        .id("hud-stop")
                        .w(px(34.0))
                        .h(px(34.0))
                        .rounded_full()
                        .bg(rgb(CORAL))
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(|d| d.opacity(0.9))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.update(cx, |st, cx| {
                                st.stop();
                                cx.notify();
                            });
                        }))
                        .child(ui_icon(icons::STOP, 11.0, GRAPHITE)),
                )
                .into_any_element()
        } else if phase == Phase::Waiting {
            div()
                .id("hud-start")
                .px(px(6.0))
                .py(px(4.0))
                .rounded(px(6.0))
                .text_size(px(13.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(rgb(CORAL))
                .cursor_pointer()
                .hover(|d| d.bg(rgba(0xffffff14)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.state.update(cx, |st, cx| {
                        st.toggle();
                        cx.notify();
                    });
                }))
                .child("Start")
                .into_any_element()
        } else if !active {
            if has_pending {
                div()
                    .id("hud-insert")
                    .px(px(6.0))
                    .py(px(4.0))
                    .text_size(px(13.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(CORAL))
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.update(cx, |st, cx| {
                            st.insert_pending();
                            cx.notify();
                        });
                    }))
                    .child(if has_access { "Insert" } else { "Enable" })
                    .into_any_element()
            } else if camera_blocked {
                div()
                    .id("hud-settings")
                    .px(px(6.0))
                    .py(px(4.0))
                    .text_size(px(13.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(CORAL))
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.update(cx, |st, cx| {
                            st.show_setup(SetupStep::Camera);
                            cx.notify();
                        });
                        (this.on_open_main)(cx);
                    }))
                    .child("Settings")
                    .into_any_element()
            } else {
                div()
                    .id("hud-open")
                    .px(px(6.0))
                    .py(px(4.0))
                    .text_size(px(13.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(CORAL))
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        (this.on_open_main)(cx);
                    }))
                    .child("Open")
                    .into_any_element()
            }
        } else {
            div().into_any_element()
        };

        let show_cancel = active || phase == Phase::Waiting;

        div()
            .w(px(HUD_WIDTH))
            .h(px(HUD_HEIGHT))
            .bg(rgba(0x00000000))
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .w(px(318.0))
                    .h(px(58.0))
                    .rounded(px(29.0))
                    .bg(rgba(0x171616f7))
                    .border_1()
                    .border_color(rgba(0xffffff24))
                    .shadow_lg()
                    .pl(px(12.0))
                    .pr(px(16.0))
                    .flex()
                    .items_center()
                    .gap(px(11.0))
                    .child(avatar)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(WHITE))
                                    .truncate()
                                    .child(SharedString::from(title)),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgba(0xffffffc2))
                                    .truncate()
                                    .child(SharedString::from(detail)),
                            ),
                    )
                    .child(trailing_action)
                    .when(show_cancel, |el| {
                        el.child(
                            div()
                                .id("hud-cancel")
                                .w(px(22.0))
                                .h(px(30.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor_pointer()
                                .hover(|d| d.opacity(0.75))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.state.update(cx, |st, cx| {
                                        st.cancel();
                                        cx.notify();
                                    });
                                }))
                                .child(ui_icon(icons::CLOSE, 13.0, WHITE)),
                        )
                    }),
            )
    }
}
