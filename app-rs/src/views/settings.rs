use gpui_kit::component::radio::{Radio, RadioGroup};
use gpui_kit::component::switch::Switch;
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    AnyElement, Context, Entity, FocusHandle, FontWeight, InteractiveElement, IntoElement,
    KeyDownEvent, ParentElement, PathPromptOptions, SharedString, StatefulInteractiveElement,
    Styled, Window, div, px, rgb,
};

use crate::platform::PrivacyPane;
use crate::services::hotkeys::{capture_shortcut, format_shortcut_label};
use crate::state::DictationState;
use crate::store::ShortcutPref;
use crate::theme::{CORAL, Palette, SWITCH_GREEN, WHITE, icons, palette, ui_icon_rotated};
use crate::views::dashboard::DashboardView;
use crate::views::sheet::{sheet_backdrop, sheet_body, sheet_card, sheet_footer, sheet_header};

pub struct SettingsDraft {
    pub advanced_open: bool,
    pub confirming_reset: bool,
    pub recording_slot: Option<usize>,
    pub capture_message: Option<String>,
    pub focus: FocusHandle,
    pub model_error: Option<String>,
    pub reset_error: Option<String>,
    pub confirming_export: bool,
    pub export_status: Option<String>,
}

impl SettingsDraft {
    pub fn open(cx: &mut Context<DashboardView>) -> Self {
        Self {
            advanced_open: false,
            confirming_reset: false,
            recording_slot: None,
            capture_message: None,
            focus: cx.focus_handle(),
            model_error: None,
            reset_error: None,
            confirming_export: false,
            export_status: None,
        }
    }
}

fn set_capturing(view: &mut DashboardView, slot: Option<usize>, cx: &mut Context<DashboardView>) {
    if let Some(d) = view.settings_draft.as_mut() {
        d.recording_slot = slot;
    }
    view.state.update(cx, |st, cx| {
        st.capturing_shortcut = slot.is_some();
        cx.notify();
    });
    view.sync_shortcuts(cx);
    cx.notify();
}

fn record_key(view: &mut DashboardView, event: &KeyDownEvent, cx: &mut Context<DashboardView>) {
    let Some(slot) = view.settings_draft.as_ref().and_then(|d| d.recording_slot) else {
        return;
    };
    cx.stop_propagation();
    let key = event.keystroke.key.as_str();
    if key == "escape" {
        set_capturing(view, None, cx);
        return;
    }
    let other = view
        .state
        .read(cx)
        .shortcuts
        .iter()
        .enumerate()
        .find(|(i, _)| *i != slot)
        .map(|(_, s)| s.pref.spec.clone());
    let m = event.keystroke.modifiers;
    let result = capture_shortcut(
        (m.control, m.alt, m.shift, m.platform),
        key,
        other.as_deref(),
    );
    match result {
        Ok(spec) => {
            view.state.update(cx, |st, cx| {
                if let Some(s) = st.shortcuts.get_mut(slot) {
                    s.pref.label = format_shortcut_label(&spec);
                    s.pref.spec = spec;
                    s.pref.enabled = true;
                }
                st.sync_shortcuts_to_store();
                cx.notify();
            });
            if let Some(d) = view.settings_draft.as_mut() {
                d.capture_message = None;
            }
            set_capturing(view, None, cx);
        }
        Err(message) => {
            if let Some(d) = view.settings_draft.as_mut() {
                d.capture_message = Some(message);
            }
            cx.notify();
        }
    }
}

pub fn render_settings_sheet(
    state: &Entity<DictationState>,
    draft: &SettingsDraft,
    cx: &mut Context<DashboardView>,
) -> AnyElement {
    let p = palette(cx);
    let s = state.read(cx);
    let shortcuts = s.shortcuts.clone();
    let any_conflict = shortcuts.iter().any(|sc| sc.conflict);
    let history_on = s.store.data.history.record_enabled;
    let learn_on = s.store.data.history.learn_enabled;
    let use_custom = s.store.data.model.use_custom;
    let custom_name = s.store.data.model.custom_name.clone();
    let active_lang = s.language();

    let mut shortcut_rows = div().flex().flex_col().gap(px(8.0));
    for (idx, sc) in shortcuts.iter().enumerate() {
        let title = if idx == 0 {
            "Start/stop dictation"
        } else {
            "Secondary"
        };
        let recording = draft.recording_slot == Some(idx);
        shortcut_rows = shortcut_rows.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .flex_1()
                        .text_size(px(13.0))
                        .text_color(rgb(p.text))
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(13.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(p.muted))
                        .child(SharedString::from(sc.pref.label.clone())),
                )
                .child(secondary_button(
                    p,
                    SharedString::from(format!("record-sc-{idx}")),
                    if recording {
                        "Press a key…"
                    } else {
                        "Record…"
                    },
                    cx.listener(move |this, _, window, cx| {
                        if let Some(d) = this.settings_draft.as_mut() {
                            d.capture_message = None;
                            d.focus.focus(window, cx);
                        }
                        set_capturing(this, Some(idx), cx);
                    }),
                )),
        );
    }

    let advanced_content = if draft.advanced_open {
        let mut model_sec =
            div()
                .pt(px(8.0))
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(section_heading(
                    p,
                    match active_lang {
                        crate::store::Language::English => "English model",
                        crate::store::Language::Spanish => "Spanish model",
                    },
                ));

        if let Some(name) = &custom_name {
            model_sec = model_sec.child(
                RadioGroup::vertical("model-radio-group")
                    .selected_index(Some(if use_custom { 1 } else { 0 }))
                    .on_change(cx.listener(|this, idx, _, cx| {
                        let custom = *idx == 1;
                        this.state.update(cx, |st, cx| {
                            st.store.data.model.use_custom = custom;
                            let _ = st.store.save();
                            cx.notify();
                        });
                    }))
                    .child(Radio::new("model-default").label("Default · Auto-AVSR Base"))
                    .child(Radio::new("model-custom").label(name.clone())),
            );
        }

        model_sec = model_sec
            .child(
                div()
                    .text_size(px(13.0))
                    .line_height(px(18.0))
                    .text_color(rgb(p.muted))
                    .child("Use a trusted Auto-AVSR Base .safetensors file (ONNX path lands in M1). Comilla keeps a local path reference."),
            )
            .when_some(draft.model_error.clone(), |el, err| {
                el.child(
                    div()
                        .text_size(px(13.0))
                        .text_color(rgb(p.error))
                        .child(SharedString::from(err)),
                )
            })
            .child(
                div().flex().child(secondary_button(
                    p,
                    "btn-choose-model",
                    if custom_name.is_some() {
                        "Replace custom model…"
                    } else {
                        "Choose custom model…"
                    },
                    cx.listener(|_, _, _, cx| {
                        let rx = cx.prompt_for_paths(PathPromptOptions {
                            files: true,
                            directories: false,
                            multiple: false,
                            prompt: Some("Choose .safetensors model".into()),
                        });
                        cx.spawn(async move |view, cx| {
                            if let Ok(Ok(Some(paths))) = rx.await {
                                if let Some(path) = paths.into_iter().next() {
                                    let _ = view.update(cx, |this, cx| {
                                        let is_st = path
                                            .extension()
                                            .and_then(|e| e.to_str())
                                            .map(|e| e.eq_ignore_ascii_case("safetensors"))
                                            .unwrap_or(false);
                                        if !is_st {
                                            if let Some(d) = this.settings_draft.as_mut() {
                                                d.model_error = Some(
                                                    "Select a .safetensors model file.".into(),
                                                );
                                            }
                                            cx.notify();
                                            return;
                                        }
                                        let name = path
                                            .file_name()
                                            .map(|n| n.to_string_lossy().to_string())
                                            .unwrap_or_else(|| "custom.safetensors".into());
                                        if let Some(d) = this.settings_draft.as_mut() {
                                            d.model_error = None;
                                        }
                                        this.state.update(cx, |st, cx| {
                                            st.store.data.model.custom_path =
                                                Some(path.to_string_lossy().to_string());
                                            st.store.data.model.custom_name = Some(name);
                                            st.store.data.model.use_custom = true;
                                            let _ = st.store.save();
                                            cx.notify();
                                        });
                                    });
                                }
                            }
                        })
                        .detach();
                    }),
                )),
            );
        Some(model_sec)
    } else {
        None
    };

    sheet_backdrop("sheet-backdrop")
        .child(
            sheet_card(p, "settings-card", 380.0)
                .track_focus(&draft.focus)
                .on_key_down(cx.listener(|this, event, _, cx| record_key(this, event, cx)))
                .child(sheet_header(
                    div()
                        .text_size(px(22.0))
                        .font_weight(FontWeight::BOLD)
                        .text_color(rgb(p.text))
                        .child("Settings"),
                ))
                .child(sheet_body(
                    "settings-body",
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(14.0))
                        .pb(px(8.0))
                // Shortcuts
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(section_heading(p, "Shortcuts"))
                        .child(shortcut_rows)
                        .when_some(draft.capture_message.clone(), |el, err| {
                            el.child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(p.error))
                                    .child(SharedString::from(err)),
                            )
                        })
                        .when(any_conflict, |el| {
                            el.child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(p.error))
                                    .child("A shortcut is in use. Release it in the other app and try again."),
                            )
                        })
                        .child(
                            div()
                                .text_size(px(13.0))
                                .line_height(px(18.0))
                                .text_color(rgb(p.muted))
                                .child("A letter, number or punctuation key needs Control, Option, Shift or Command. The two shortcuts cannot be the same."),
                        )
                        .child(div().flex().child(secondary_button(
                            p,
                            "restore-shortcuts",
                            "Restore defaults",
                            cx.listener(|this, _, _, cx| {
                                this.state.update(cx, |st, cx| {
                                    for (slot, pref) in
                                        st.shortcuts.iter_mut().zip(ShortcutPref::default_slots())
                                    {
                                        slot.pref = pref;
                                    }
                                    st.sync_shortcuts_to_store();
                                    cx.notify();
                                });
                                if let Some(d) = this.settings_draft.as_mut() {
                                    d.capture_message = None;
                                }
                                set_capturing(this, None, cx);
                            }),
                        ))),
                )
                .child(divider(p))
                // Permissions
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(section_heading(p, "Permissions"))
                        .child(
                            div()
                                .flex()
                                .gap(px(8.0))
                                .child(secondary_button(
                                    p,
                                    "set-perm-cam",
                                    "Camera…",
                                    cx.listener(|this, _, _, cx| {
                                        this.state.update(cx, |st, cx| {
                                            st.open_privacy_settings(PrivacyPane::Camera);
                                            cx.notify();
                                        });
                                    }),
                                ))
                                .child(secondary_button(
                                    p,
                                    "set-perm-ax",
                                    "Accessibility…",
                                    cx.listener(|this, _, _, cx| {
                                        this.state.update(cx, |st, cx| {
                                            st.open_privacy_settings(PrivacyPane::Accessibility);
                                            cx.notify();
                                        });
                                    }),
                                )),
                        ),
                )
                .child(divider(p))
                // History: opt-in, off by default, never video
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(section_heading(p, "History"))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .text_size(px(13.0))
                                .text_color(rgb(p.text))
                                .child("Record history")
                                .child(
                                    Switch::new("set-hist-rec")
                                        .checked(history_on)
                                        .color(rgb(SWITCH_GREEN))
                                        .on_click(cx.listener(|this, checked, _, cx| {
                                            let val = *checked;
                                            this.state.update(cx, |st, cx| {
                                                st.set_record_history(val);
                                                cx.notify();
                                            });
                                        })),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .text_size(px(13.0))
                                .text_color(rgb(if history_on { p.text } else { p.muted }))
                                .child("Learn from history")
                                .child(
                                    Switch::new("set-hist-learn")
                                        .checked(learn_on)
                                        .color(rgb(SWITCH_GREEN))
                                        .on_click(cx.listener(|this, checked, _, cx| {
                                            if !this.state.read(cx).store.data.history.record_enabled {
                                                return;
                                            }
                                            let val = *checked;
                                            this.state.update(cx, |st, cx| {
                                                st.set_learn_history(val);
                                                cx.notify();
                                            });
                                        })),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(13.0))
                                .line_height(px(18.0))
                                .text_color(rgb(p.muted))
                                .child("Keeps dictated text, app identifiers and counts on this Mac. Never video."),
                        )
                        .child(export_section(p, history_on, draft, cx))
                        .when_some(draft.reset_error.clone(), |el, err| {
                            el.child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(rgb(p.error))
                                    .child(SharedString::from(err)),
                            )
                        })
                        .child(if draft.confirming_reset {
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .text_size(px(12.0))
                                        .text_color(rgb(p.error))
                                        .child("Delete all history and counts? You cannot undo this."),
                                )
                                .child(
                                    div()
                                        .id("set-reset-confirm")
                                        .px(px(10.0))
                                        .py(px(4.0))
                                        .rounded(px(6.0))
                                        .bg(rgb(CORAL))
                                        .text_size(px(12.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(WHITE))
                                        .cursor_pointer()
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let res = this.state.update(cx, |st, cx| {
                                                let r = st.store.reset_history();
                                                cx.notify();
                                                r
                                            });
                                            if let Some(d) = this.settings_draft.as_mut() {
                                                d.confirming_reset = false;
                                                d.reset_error = res.err().map(|e| e.to_string());
                                            }
                                            cx.notify();
                                        }))
                                        .child("Delete"),
                                )
                                .child(secondary_button(
                                    p,
                                    "set-reset-cancel",
                                    "Cancel",
                                    cx.listener(|this, _, _, cx| {
                                        if let Some(d) = this.settings_draft.as_mut() {
                                            d.confirming_reset = false;
                                        }
                                        cx.notify();
                                    }),
                                ))
                                .into_any_element()
                        } else {
                            div()
                                .flex()
                                .child(secondary_button(
                                    p,
                                    "set-reset-btn",
                                    "Reset…",
                                    cx.listener(|this, _, _, cx| {
                                        if let Some(d) = this.settings_draft.as_mut() {
                                            d.confirming_reset = true;
                                        }
                                        cx.notify();
                                    }),
                                ))
                                .into_any_element()
                        }),
                )
                .child(divider(p))
                // Advanced disclosure
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .id("set-adv-toggle")
                                .debug_selector(|| "set-adv-toggle".into())
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if let Some(d) = this.settings_draft.as_mut() {
                                        d.advanced_open = !d.advanced_open;
                                    }
                                    cx.notify();
                                }))
                                .child(ui_icon_rotated(
                                    icons::CHEVRON_DOWN,
                                    14.0,
                                    p.muted,
                                    if draft.advanced_open { 0.0 } else { -90.0 },
                                ))
                                .child(section_heading(p, "Advanced")),
                        )
                        .when_some(advanced_content, |el, content| el.child(content)),
                ),
                ))
                .child(sheet_footer(
                    p,
                    "settings-footer",
                    div()
                        .flex()
                        .justify_end()
                        .child(
                            div()
                                .id("set-done")
                                .px(px(16.0))
                                .py(px(6.0))
                                .rounded(px(7.0))
                                .bg(rgb(p.pill_bg))
                                .text_size(px(13.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(p.pill_fg))
                                .cursor_pointer()
                                .hover(|d| d.opacity(0.9))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    set_capturing(this, None, cx);
                                    this.settings_draft = None;
                                    this.state.update(cx, |st, cx| {
                                        st.close_sheet();
                                        cx.notify();
                                    });
                                }))
                                .child("Done"),
                        ),
                )),
        )
        .into_any_element()
}

fn export_section(
    p: Palette,
    history_on: bool,
    draft: &SettingsDraft,
    cx: &mut Context<DashboardView>,
) -> AnyElement {
    let mut section = div().flex().flex_col().gap(px(8.0)).when_some(
        draft.export_status.clone(),
        |el, status| {
            el.child(
                div()
                    .debug_selector(|| "set-export-status".into())
                    .text_size(px(12.0))
                    .text_color(rgb(p.text))
                    .child(SharedString::from(status)),
            )
        },
    );
    if !history_on {
        section = section.child(
            div().flex().child(
                div()
                    .id("set-export-off")
                    .debug_selector(|| "set-export-off".into())
                    .px(px(11.0))
                    .py(px(4.0))
                    .rounded(px(6.0))
                    .border_1()
                    .border_color(p.tint(0x17))
                    .text_size(px(12.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(p.muted))
                    .child("Export dataset…"),
            ),
        );
    } else if draft.confirming_export {
        section = section
            .child(
                div()
                    .text_size(px(12.0))
                    .line_height(px(17.0))
                    .text_color(rgb(p.muted))
                    .child("The folder stays on this Mac. It contains dictated text pairs only: the recognized words and any corrections. No video, frames or audio."),
            )
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .child(secondary_button(
                        p,
                        "set-export-choose",
                        "Choose folder…",
                        cx.listener(|this, _, _, cx| choose_export_folder(this, cx)),
                    ))
                    .child(secondary_button(
                        p,
                        "set-export-cancel",
                        "Cancel",
                        cx.listener(|this, _, _, cx| {
                            if let Some(d) = this.settings_draft.as_mut() {
                                d.confirming_export = false;
                            }
                            cx.notify();
                        }),
                    )),
            );
    } else {
        section = section.child(div().flex().child(secondary_button(
            p,
            "set-export-btn",
            "Export dataset…",
            cx.listener(|this, _, _, cx| {
                if let Some(d) = this.settings_draft.as_mut() {
                    d.confirming_export = true;
                    d.export_status = None;
                }
                cx.notify();
            }),
        )));
    }
    section.into_any_element()
}

/// The open panel. Cancelling it says nothing.
fn choose_export_folder(view: &mut DashboardView, cx: &mut Context<DashboardView>) {
    if let Some(d) = view.settings_draft.as_mut() {
        d.confirming_export = false;
    }
    cx.notify();
    let rx = cx.prompt_for_paths(PathPromptOptions {
        files: false,
        directories: true,
        multiple: false,
        prompt: Some("Export".into()),
    });
    cx.spawn(async move |view, cx| {
        let picked = match rx.await {
            Ok(Ok(Some(paths))) => Ok(paths.into_iter().next()),
            Ok(Err(err)) => Err(err.to_string()),
            _ => Ok(None),
        };
        let _ = view.update(cx, |this, cx| {
            let status = match picked {
                Ok(Some(parent)) => this.state.read(cx).store.export_dataset(&parent),
                Ok(None) => return,
                Err(message) => message,
            };
            if let Some(d) = this.settings_draft.as_mut() {
                d.export_status = Some(status);
            }
            cx.notify();
        });
    })
    .detach();
}

fn section_heading(p: Palette, text: &'static str) -> impl IntoElement {
    div()
        .text_size(px(13.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(p.text))
        .child(text)
}

fn divider(p: Palette) -> impl IntoElement {
    div().h(px(1.0)).bg(p.tint(0x17))
}

fn secondary_button(
    p: Palette,
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    on_click: impl Fn(&gpui_kit::ClickEvent, &mut Window, &mut gpui_kit::App) + 'static,
) -> impl IntoElement {
    let id: SharedString = id.into();
    let selector = id.to_string();
    div()
        .id(id)
        .debug_selector(move || selector)
        .px(px(11.0))
        .py(px(4.0))
        .rounded(px(6.0))
        .bg(rgb(p.surface))
        .border_1()
        .border_color(p.tint(0x26))
        .text_size(px(12.0))
        .font_weight(FontWeight::MEDIUM)
        .text_color(rgb(p.text))
        .cursor_pointer()
        .hover(move |d| d.bg(p.tint(0x08)))
        .on_click(on_click)
        .child(label.into())
}
