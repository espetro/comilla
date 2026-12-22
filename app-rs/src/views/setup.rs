use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    AnyElement, Context, Entity, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, div, px, rgb,
};

use crate::backends::CameraAccess;
use crate::platform::{self, PrivacyPane};
use crate::services::hotkeys::shortcut_parts;
use crate::state::{DictationState, SetupStep};
use crate::theme::{
    GRAPHITE, LEMON, Palette, SWITCH_GREEN, VERMILION, comilla_mark, dot_grid, icons, palette,
    ui_icon,
};
use crate::views::dashboard::{DashboardView, render_camera_preview, render_language_picker};

pub fn render_setup_body(
    state: &Entity<DictationState>,
    step: SetupStep,
    word_count: usize,
    cx: &mut Context<DashboardView>,
) -> AnyElement {
    let p = palette(cx);
    let light = !p.dark;
    let accent = if light { VERMILION } else { LEMON };
    let s = state.read(cx);
    let languages = s.languages.clone();
    let lang = s.language();
    let example = lang.example();
    let words: Vec<&str> = example.split_whitespace().collect();
    let shown_count = word_count.clamp(1, words.len().max(1));
    let shown_text = words[..shown_count].join(" ");
    let camera_access = s.camera_access;
    let camera_blocked = s.camera_blocked();
    let camera_on = s.setup_preview;
    let preview = s.preview.clone();
    let has_access = s.has_access;
    let active_keys: Vec<(String, String)> = s
        .shortcuts
        .iter()
        .filter(|s| s.pref.enabled && !s.conflict)
        .map(|s| shortcut_parts(&s.pref.spec))
        .collect();
    let shortcut_hint = s.active_shortcut_hint();
    let phrases_enabled = s.phrases().enabled;
    let has_transcript = !s.transcript.is_empty();
    let repair_checked = s.repair_checked;

    let title: &'static str = match step {
        SetupStep::Camera if camera_access == CameraAccess::Restricted => {
            "Camera access is restricted"
        }
        SetupStep::Camera if camera_blocked => "Turn on camera access",
        SetupStep::Camera => "Type with your lips",
        SetupStep::Typing if has_access => "Direct typing is on",
        SetupStep::Typing => "Type in other apps",
        SetupStep::Repair => "Reconnect Comilla",
        SetupStep::Practice => "Try a short sentence",
    };

    let detail: String = match step {
        SetupStep::Camera if camera_access == CameraAccess::Restricted => {
            "This Mac limits camera use. Check Screen Time or ask your administrator for access."
                .into()
        }
        SetupStep::Camera if camera_blocked => {
            "In System Settings, go to Privacy & Security → Camera. Turn on Comilla, then return here."
                .into()
        }
        SetupStep::Camera => {
            "Comilla uses your camera to read your lips. Video stays on this Mac. The microphone stays off."
                .into()
        }
        SetupStep::Typing if has_access => {
            "Comilla can read the field you select and type at your cursor. If you switch fields, typing stops."
                .into()
        }
        SetupStep::Typing => {
            "Accessibility lets Comilla read the field you select and type at your cursor. In System Settings, turn on Comilla under Accessibility."
                .into()
        }
        SetupStep::Repair => {
            "If Comilla or Silent Prompt is listed, select that entry and click −. Click + to add this copy of Comilla. Turn it on."
                .into()
        }
        SetupStep::Practice => {
            let phrase_part = if phrases_enabled {
                "one of your saved phrases.".to_string()
            } else {
                format!("“{example}”")
            };
            if active_keys.is_empty() {
                format!(
                    "Click Start dictation. Click a field, then Start in the floating bar. Mouth {phrase_part} Click Stop to finish."
                )
            } else {
                format!(
                    "Click a text field. Press {shortcut_hint}. Wait for the lip preview, then mouth {phrase_part} Press the same keys to stop."
                )
            }
        }
    };

    let illustration: AnyElement = match step {
        SetupStep::Camera => {
            let remaining = if shown_count < words.len() {
                format!(" {}", words[shown_count..].join(" "))
            } else {
                String::new()
            };
            div()
                .w_full()
                .h_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(10.0))
                .child(match preview {
                    Some(image) => {
                        render_camera_preview(image, 200.0, 112.0, 12.0).into_any_element()
                    }
                    None => comilla_mark(76.0, accent).into_any_element(),
                })
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(3.0))
                        .text_size(px(17.0))
                        .font_weight(FontWeight::MEDIUM)
                        .child(
                            div()
                                .text_color(rgb(p.text))
                                .child(SharedString::from(shown_text)),
                        )
                        .when(!remaining.is_empty(), |el| {
                            el.child(
                                div()
                                    .text_color(p.text_alpha(0x73))
                                    .child(SharedString::from(remaining)),
                            )
                        })
                        .child(
                            div()
                                .w(px(2.0))
                                .h(px(20.0))
                                .rounded(px(1.0))
                                .bg(rgb(accent)),
                        ),
                )
                .into_any_element()
        }
        SetupStep::Typing | SetupStep::Repair => div()
            .w_full()
            .h_full()
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .w(px(260.0))
                    .p(px(15.0))
                    .rounded(px(16.0))
                    .bg(rgb(p.surface))
                    .shadow_md()
                    .border_1()
                    .border_color(p.tint(0x14))
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.0))
                            .text_size(px(14.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(p.text))
                            .child(ui_icon(icons::ACCESSIBILITY, 15.0, p.text))
                            .child("Accessibility"),
                    )
                    .child(div().h(px(1.0)).bg(p.tint(0x14)))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(9.0))
                                    .child(
                                        div()
                                            .w(px(36.0))
                                            .h(px(36.0))
                                            .rounded(px(9.0))
                                            .bg(rgb(LEMON))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(comilla_mark(22.0, VERMILION)),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(13.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(p.text))
                                            .child("Comilla"),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.0))
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(if has_access {
                                        SWITCH_GREEN
                                    } else {
                                        p.muted
                                    }))
                                    .when(has_access, |d| {
                                        d.child(ui_icon(icons::CHECK_CIRCLE, 13.0, SWITCH_GREEN))
                                    })
                                    .child(if has_access { "Allowed" } else { "No access" }),
                            ),
                    ),
            )
            .into_any_element(),
        SetupStep::Practice => {
            let mut key_row = div().flex().items_center().gap(px(10.0));
            if active_keys.is_empty() {
                key_row = key_row.child(keycap(p, "Start dictation"));
            } else {
                for (i, (symbols, key)) in active_keys.iter().enumerate() {
                    if i > 0 {
                        key_row = key_row.child(
                            div()
                                .text_size(px(13.0))
                                .text_color(rgb(p.muted))
                                .child("or"),
                        );
                    }
                    key_row = key_row.child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .when(!symbols.is_empty(), |el| {
                                el.child(keycap(p, symbols.clone()))
                            })
                            .child(keycap(p, key.clone())),
                    );
                }
            }
            div()
                .w_full()
                .h_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(16.0))
                .child(key_row)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .text_size(px(13.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(p.text))
                        .child(ui_icon(icons::CHECK_CIRCLE, 15.0, SWITCH_GREEN))
                        .child("Direct typing is on"),
                )
                .into_any_element()
        }
    };

    let supplement: AnyElement = match step {
        SetupStep::Camera => div()
            .flex()
            .justify_center()
            .child(render_language_picker(
                lang,
                &languages,
                false,
                cx,
                |this, l, cx| {
                    this.state.update(cx, |st, cx| {
                        st.set_language(l);
                        cx.notify();
                    });
                },
            ))
            .into_any_element(),
        SetupStep::Typing if !has_access => div()
            .id("setup-repair-link")
            .text_size(px(13.0))
            .text_color(rgb(p.text))
            .underline()
            .cursor_pointer()
            .on_click(cx.listener(|this, _, _, cx| {
                this.state.update(cx, |st, cx| {
                    st.setup = Some(SetupStep::Repair);
                    st.repair_checked = false;
                    cx.notify();
                });
            }))
            .child("Already on or can’t find Comilla?")
            .into_any_element(),
        SetupStep::Repair => div()
            .id("setup-reveal-finder")
            .px(px(12.0))
            .py(px(5.0))
            .rounded(px(6.0))
            .bg(rgb(p.surface))
            .border_1()
            .border_color(p.tint(0x26))
            .text_size(px(13.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(p.text))
            .cursor_pointer()
            .hover(move |d| d.bg(p.tint(0x08)))
            .on_click(cx.listener(|_, _, _, _| {
                platform::reveal_current_app();
            }))
            .child("Show Comilla in Finder")
            .into_any_element(),
        SetupStep::Practice => div()
            .flex()
            .items_center()
            .justify_center()
            .gap(px(6.0))
            .text_size(px(13.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(p.text))
            .child(ui_icon(icons::SEARCH, 15.0, SWITCH_GREEN))
            .child("Check the words before you send them.")
            .into_any_element(),
        _ => div().into_any_element(),
    };

    let opens_settings = match step {
        SetupStep::Camera => camera_access == CameraAccess::Denied,
        SetupStep::Typing | SetupStep::Repair => !has_access,
        SetupStep::Practice => false,
    };

    let action_title: &'static str = match step {
        SetupStep::Camera if camera_access == CameraAccess::Restricted => "Close setup",
        SetupStep::Camera if camera_blocked => "Open Camera Settings",
        SetupStep::Camera if camera_access == CameraAccess::NotDetermined => {
            "Continue to camera access"
        }
        SetupStep::Camera => "Continue",
        SetupStep::Typing | SetupStep::Repair if has_access => "Continue",
        SetupStep::Typing | SetupStep::Repair => "Open Accessibility Settings",
        SetupStep::Practice if has_transcript => "Return to my text",
        SetupStep::Practice if active_keys.is_empty() => "Start dictation",
        SetupStep::Practice => "Practice in Comilla",
    };

    let footer: AnyElement = if step == SetupStep::Typing
        && !has_access
        && camera_access == CameraAccess::Authorized
        && !has_transcript
    {
        div()
            .id("setup-try-without")
            .text_size(px(12.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(p.muted))
            .cursor_pointer()
            .hover(move |d| d.text_color(rgb(p.text)))
            .on_click(cx.listener(|this, _, _, cx| {
                this.state.update(cx, |st, cx| {
                    st.finish_setup();
                    st.preview_camera();
                    cx.notify();
                });
            }))
            .child("Try in Comilla without direct typing")
            .into_any_element()
    } else if step == SetupStep::Repair {
        div()
            .id("setup-check-again")
            .text_size(px(12.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(p.muted))
            .cursor_pointer()
            .hover(move |d| d.text_color(rgb(p.text)))
            .on_click(cx.listener(|this, _, _, cx| {
                this.state.update(cx, |st, cx| {
                    st.refresh_access();
                    st.repair_checked = true;
                    if st.has_access {
                        st.setup = Some(if st.camera_access == CameraAccess::Authorized {
                            SetupStep::Practice
                        } else {
                            SetupStep::Camera
                        });
                    }
                    cx.notify();
                });
            }))
            .child(if repair_checked {
                "Still off. Check again"
            } else {
                "Check access again"
            })
            .into_any_element()
    } else if step == SetupStep::Practice && !has_transcript && !active_keys.is_empty() {
        div()
            .text_size(px(12.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(p.muted))
            .child("Practice uses the camera and keeps the text here.")
            .into_any_element()
    } else {
        div()
            .flex()
            .items_center()
            .gap(px(5.0))
            .text_size(px(12.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(rgb(p.muted))
            .child(ui_icon(
                if camera_on {
                    icons::VIDEO
                } else {
                    icons::VIDEO_OFF
                },
                13.0,
                p.muted,
            ))
            .child(if camera_on { "Camera on" } else { "Camera off" })
            .into_any_element()
    };

    div()
        .flex_1()
        .flex()
        .flex_col()
        .min_h_0()
        .child(
            div()
                .id("setup-body")
                .debug_selector(|| "setup-body".into())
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
                        .bg(rgb(if light { LEMON } else { GRAPHITE }))
                        .mb(px(12.0))
                        .child(dot_grid(light))
                        .child(illustration),
                )
                .child(
                    div()
                        .text_size(px(24.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(p.text))
                        .child(title),
                )
                .child(
                    div()
                        .max_w(px(338.0))
                        .pt(px(8.0))
                        .text_size(px(14.0))
                        .line_height(px(20.0))
                        .text_color(p.text_alpha(0xd1))
                        .child(SharedString::from(detail)),
                )
                .child(div().pt(px(14.0)).child(supplement)),
        )
        .child(
            div()
                .id("setup-cta")
                .debug_selector(|| "setup-cta".into())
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
                .gap(px(8.0))
                .cursor_pointer()
                .hover(|d| d.opacity(0.92))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.state.update(cx, |st, cx| {
                        match step {
                            SetupStep::Camera if st.camera_access == CameraAccess::Restricted => {
                                st.finish_setup();
                            }
                            SetupStep::Camera if st.camera_blocked() => {
                                platform::open_privacy_settings(PrivacyPane::Camera);
                            }
                            SetupStep::Camera if st.camera_access == CameraAccess::Authorized => {
                                st.setup = Some(SetupStep::Typing);
                            }
                            SetupStep::Camera => {
                                let status = st.request_camera();
                                if status == CameraAccess::Authorized {
                                    st.setup = Some(SetupStep::Typing);
                                }
                            }
                            SetupStep::Typing | SetupStep::Repair => {
                                if st.has_access {
                                    st.setup =
                                        Some(if st.camera_access == CameraAccess::Authorized {
                                            SetupStep::Practice
                                        } else {
                                            SetupStep::Camera
                                        });
                                } else {
                                    platform::open_privacy_settings(PrivacyPane::Accessibility);
                                }
                            }
                            SetupStep::Practice => {
                                let empty_tx = st.transcript.is_empty();
                                let no_keys = st.active_shortcut_labels().is_empty();
                                st.finish_setup();
                                if empty_tx {
                                    if no_keys {
                                        st.start_from_window();
                                    } else {
                                        st.preview_camera();
                                    }
                                }
                            }
                        }
                        cx.notify();
                    });
                }))
                .child(action_title)
                .when(opens_settings, |d| {
                    d.child(ui_icon(icons::EXTERNAL_LINK, 14.0, p.pill_fg))
                }),
        )
        .child(
            div()
                .flex_shrink_0()
                .h(px(36.0))
                .flex()
                .items_center()
                .justify_center()
                .child(footer),
        )
        .into_any_element()
}

fn keycap(p: Palette, label: impl Into<SharedString>) -> impl IntoElement {
    div()
        .min_w(px(48.0))
        .h(px(48.0))
        .px(px(12.0))
        .rounded(px(12.0))
        .bg(rgb(p.keycap_bg))
        .border_b_4()
        .border_color(rgb(p.keycap_edge))
        .shadow_md()
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(19.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(p.text))
        .child(label.into())
}
