use std::sync::Arc;

use gpui_kit::component::input::{InputEvent, Textarea, TextareaState};
use gpui_kit::component::switch::Switch;
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    AnyElement, App, AppContext, Context, Entity, FocusHandle, FontWeight, InteractiveElement,
    IntoElement, MouseButton, ObjectFit, ParentElement, Render, RenderImage, SharedString,
    StatefulInteractiveElement, Styled, StyledImage, Subscription, Window, div, img, px, relative,
    rgb, rgba,
};

use crate::state::{DictationState, Phase, PrimaryAction, SetupStep, Sheet, format_duration};
use crate::store::Language;
use crate::theme::{
    CORAL, GRAPHITE, LEMON, Palette, SWITCH_GREEN, VERMILION, WHITE, comilla_mark, dot_grid, icons,
    palette, ui_icon,
};
use crate::views::model_setup::render_model_setup;
use crate::views::phrases::{PhrasesDraft, render_phrases_sheet};
use crate::views::settings::{SettingsDraft, render_settings_sheet};
use crate::views::setup::render_setup_body;

pub struct DashboardView {
    pub state: Entity<DictationState>,
    pub options_open: bool,
    pub setup_word_count: usize,
    pub model_focus: FocusHandle,
    pub settings_draft: Option<SettingsDraft>,
    pub phrases_draft: Option<PhrasesDraft>,
    /// The editor for held words, alive while there are any.
    pub review_editor: Option<(Entity<TextareaState>, Subscription)>,
    on_sync_shortcuts: Box<dyn Fn(&mut App)>,
    on_quit: Box<dyn Fn(&mut App)>,
}

impl DashboardView {
    pub fn new(
        state: Entity<DictationState>,
        on_sync_shortcuts: impl Fn(&mut App) + 'static,
        on_quit: impl Fn(&mut App) + 'static,
        cx: &mut Context<Self>,
    ) -> Self {
        Self {
            state,
            options_open: false,
            setup_word_count: 1,
            model_focus: cx.focus_handle(),
            settings_draft: None,
            phrases_draft: None,
            review_editor: None,
            on_sync_shortcuts: Box::new(on_sync_shortcuts),
            on_quit: Box::new(on_quit),
        }
    }

    pub fn focus_model_setup(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.state.read(cx).model_setup.is_some() {
            self.model_focus.focus(window, cx);
        }
    }

    pub fn open_settings(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let can = self.state.read(cx).can_configure();
        if !can {
            return;
        }
        let draft = SettingsDraft::open(cx);
        self.settings_draft = Some(draft);
        self.phrases_draft = None;
        self.options_open = false;
        self.state.update(cx, |st, cx| {
            st.show_sheet(Sheet::Settings);
            cx.notify();
        });
        cx.notify();
    }

    pub fn open_phrases(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let can = self.state.read(cx).can_configure();
        if !can {
            return;
        }
        let (language, list) = {
            let s = self.state.read(cx);
            (s.language(), s.phrases())
        };
        let draft = PhrasesDraft::open(language, list, window, cx);
        self.phrases_draft = Some(draft);
        self.settings_draft = None;
        self.options_open = false;
        self.state.update(cx, |st, cx| {
            st.show_sheet(Sheet::Phrases);
            cx.notify();
        });
        cx.notify();
    }

    /// Keeps the review editor in step with the held words. Typing in it goes
    /// straight to the state, so Insert from the tray or HUD sends the edit.
    fn sync_review_editor(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let pending = {
            let s = self.state.read(cx);
            (s.holding_for_insert() && !s.phase.is_active()).then(|| s.pending.clone())
        };
        let Some(pending) = pending else {
            self.review_editor = None;
            return;
        };
        if let Some((editor, _)) = &self.review_editor {
            if editor.read(cx).value() != pending.as_str() {
                editor.update(cx, |ed, cx| ed.set_value(pending, window, cx));
            }
            return;
        }
        let editor = cx.new(|cx| TextareaState::new(window, cx).default_value(pending));
        let subscription = cx.subscribe(&editor, |this, editor, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                let text = editor.read(cx).value().to_string();
                this.state.update(cx, |st, cx| {
                    st.revise_pending(text);
                    cx.notify();
                });
            }
        });
        self.review_editor = Some((editor, subscription));
    }

    pub fn sync_shortcuts(&self, cx: &mut App) {
        (self.on_sync_shortcuts)(cx);
    }

    fn render_header(&self, setup: Option<SetupStep>, cx: &mut Context<Self>) -> AnyElement {
        let p = palette(cx);
        let bare = self.state.read(cx).model_setup.is_some();
        div()
            .on_mouse_down(MouseButton::Left, |_, window, _| window.start_window_move())
            .h(px(38.0))
            .mb(px(6.0))
            .flex()
            .items_center()
            .justify_center()
            .relative()
            .when_some(setup.filter(|st| *st != SetupStep::Camera), |el, step| {
                el.child(
                    div()
                        .id("setup-back")
                        .absolute()
                        .left(px(50.0))
                        .w(px(30.0))
                        .h(px(30.0))
                        .rounded(px(8.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(move |d| d.bg(p.tint(0x0c)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.state.update(cx, |st, cx| {
                                st.setup = Some(match step {
                                    SetupStep::Repair | SetupStep::Practice => SetupStep::Typing,
                                    _ => SetupStep::Camera,
                                });
                                cx.notify();
                            });
                        }))
                        .child(ui_icon(icons::CHEVRON_LEFT, 16.0, p.text)),
                )
            })
            .child(
                div()
                    .text_size(px(14.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(p.text))
                    .child("Comilla"),
            )
            .child(if bare {
                div().into_any_element()
            } else if let Some(step) = setup {
                let label = if step == SetupStep::Practice {
                    "Done"
                } else {
                    "Skip"
                };
                div()
                    .id("setup-skip")
                    .absolute()
                    .right_0()
                    .px(px(6.0))
                    .h(px(30.0))
                    .rounded(px(8.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_size(px(13.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(p.text))
                    .cursor_pointer()
                    .hover(move |d| d.bg(p.tint(0x0c)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.state.update(cx, |st, cx| {
                            st.finish_setup();
                            cx.notify();
                        });
                    }))
                    .child(label)
                    .into_any_element()
            } else {
                div()
                    .id("options-btn")
                    .absolute()
                    .right_0()
                    .w(px(28.0))
                    .h(px(28.0))
                    .rounded(px(7.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .when(self.options_open, |d| d.bg(p.tint(0x10)))
                    .hover(move |d| d.bg(p.tint(0x0c)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.options_open = !this.options_open;
                        cx.notify();
                    }))
                    .child(ui_icon(icons::ELLIPSIS, 15.0, p.icon_muted))
                    .into_any_element()
            })
            .into_any_element()
    }

    fn render_options_menu(&self, cx: &mut Context<Self>) -> AnyElement {
        let p = palette(cx);
        let s = self.state.read(cx);
        let can_cfg = s.can_configure();
        let can_preview = can_cfg && !s.camera_blocked() && !s.holding_for_insert();
        let active = s.phase.is_active();
        div()
            .id("options-menu")
            .absolute()
            .top(px(40.0))
            .right(px(16.0))
            .w(px(214.0))
            .rounded(px(10.0))
            .bg(rgba((p.sheet << 8) | 0xf8))
            .border_1()
            .border_color(p.tint(0x1f))
            .shadow_lg()
            .p(px(5.0))
            .flex()
            .flex_col()
            .gap(px(1.0))
            .child(self.menu_item(
                "opt-settings",
                "Settings…",
                Some("⌘,"),
                can_cfg,
                cx,
                |this, w, cx| {
                    this.open_settings(w, cx);
                },
            ))
            .child(self.menu_item(
                "opt-phrases",
                "Saved phrases…",
                None,
                can_cfg,
                cx,
                |this, w, cx| {
                    this.open_phrases(w, cx);
                },
            ))
            .child(
                self.menu_item("opt-setup", "Setup…", None, can_cfg, cx, |this, _, cx| {
                    this.options_open = false;
                    this.setup_word_count = 1;
                    this.state.update(cx, |st, cx| {
                        st.show_setup(SetupStep::Camera);
                        cx.notify();
                    });
                }),
            )
            .child(self.menu_item(
                "opt-preview",
                "Preview camera",
                None,
                can_preview,
                cx,
                |this, _, cx| {
                    this.options_open = false;
                    this.state.update(cx, |st, cx| {
                        st.preview_camera();
                        cx.notify();
                    });
                },
            ))
            .when(std::env::var_os("COMILLA_DEMO").is_some(), |menu| {
                menu.child(div().h(px(1.0)).mx(px(10.0)).my(px(4.0)).bg(p.tint(0x18)))
                    .child(self.menu_item(
                        "opt-demo-review",
                        "Demo: Review pending",
                        None,
                        !active,
                        cx,
                        |this, _, cx| {
                            this.options_open = false;
                            this.state.update(cx, |st, cx| {
                                st.simulate_pending_review();
                                cx.notify();
                            });
                        },
                    ))
                    .child(self.menu_item(
                        "opt-demo-problem",
                        "Demo: Error state",
                        None,
                        !active,
                        cx,
                        |this, _, cx| {
                            this.options_open = false;
                            this.state.update(cx, |st, cx| {
                                st.show_demo_problem("Face the camera");
                                cx.notify();
                            });
                        },
                    ))
            })
            .child(div().h(px(1.0)).mx(px(10.0)).my(px(4.0)).bg(p.tint(0x18)))
            .child(self.menu_item(
                "opt-about",
                "About Comilla",
                None,
                true,
                cx,
                |this, _, cx| {
                    this.options_open = false;
                    crate::platform::show_about_panel();
                    cx.notify();
                },
            ))
            .child(self.menu_item(
                "opt-quit",
                "Quit Comilla",
                Some("⌘Q"),
                true,
                cx,
                |this, _, cx| {
                    this.options_open = false;
                    (this.on_quit)(cx);
                },
            ))
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn menu_item(
        &self,
        id: &'static str,
        label: &'static str,
        kbd: Option<&'static str>,
        enabled: bool,
        cx: &mut Context<Self>,
        handler: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
    ) -> AnyElement {
        let p = palette(cx);
        div()
            .id(id)
            .px(px(10.0))
            .py(px(5.0))
            .rounded(px(6.0))
            .flex()
            .items_center()
            .justify_between()
            .text_size(px(13.0))
            .text_color(rgb(if enabled { p.text } else { p.disabled }))
            .when(enabled, |d| {
                d.cursor_pointer()
                    .hover(move |h| h.bg(p.tint(0x0f)))
                    .on_click(cx.listener(move |this, _, w, cx| {
                        handler(this, w, cx);
                    }))
            })
            .child(label)
            .when_some(kbd, |el, k| {
                el.child(
                    div()
                        .text_size(px(12.0))
                        .text_color(rgb(p.icon_muted))
                        .child(k),
                )
            })
            .into_any_element()
    }

    fn render_viewfinder(&self, cx: &mut Context<Self>) -> AnyElement {
        let (
            phase,
            has_result,
            active,
            status,
            hint,
            seconds,
            has_preview,
            camera_blocked,
            transcript,
            draft,
            holding,
            preview,
        ) = {
            let s = self.state.read(cx);
            (
                s.phase.clone(),
                s.has_result(),
                s.phase.is_active(),
                s.status(),
                s.hint(),
                s.seconds,
                s.has_preview_frame,
                s.camera_blocked(),
                s.transcript.clone(),
                s.draft.clone(),
                s.holding_for_insert(),
                s.preview.clone(),
            )
        };
        let light = !palette(cx).dark && !active && !has_result;
        let bg = if light { LEMON } else { GRAPHITE };
        let fg = if light { GRAPHITE } else { WHITE };

        let top_left: AnyElement = match &phase {
            Phase::Recording => div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(div().w(px(7.0)).h(px(7.0)).rounded_full().bg(rgb(CORAL)))
                .child(SharedString::from(status.clone()))
                .into_any_element(),
            Phase::Starting => div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .child(ui_icon(icons::VIDEO, 13.0, fg))
                .child("Starting…")
                .into_any_element(),
            Phase::Reading => div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .child(div().w(px(7.0)).h(px(7.0)).rounded_full().bg(rgb(LEMON)))
                .child("Finishing…")
                .into_any_element(),
            _ if has_result => div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .text_color(rgb(CORAL))
                .child(ui_icon(
                    if holding {
                        icons::TEXT_CURSOR
                    } else {
                        icons::CHECK_CIRCLE
                    },
                    13.0,
                    CORAL,
                ))
                .child(SharedString::from(status.clone()))
                .into_any_element(),
            _ => div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .child(ui_icon(icons::VIDEO_OFF, 13.0, fg))
                .child("Camera off")
                .into_any_element(),
        };

        let top_right: AnyElement = if active {
            div()
                .text_size(px(12.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(rgba(0xffffffd6))
                .child(format_duration(seconds))
                .into_any_element()
        } else if has_result {
            div()
                .id("vf-clear")
                .debug_selector(|| "vf-clear".into())
                .px(px(6.0))
                .py(px(2.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .hover(|d| d.bg(rgba(0xffffff1a)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.state.update(cx, |st, cx| {
                        st.clear();
                        cx.notify();
                    });
                }))
                .child("Clear")
                .into_any_element()
        } else if !camera_blocked {
            div()
                .id("vf-preview")
                .flex()
                .items_center()
                .gap(px(4.0))
                .px(px(4.0))
                .py(px(2.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .hover(|d| d.bg(rgba(0x0000000d)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.state.update(cx, |st, cx| {
                        st.preview_camera();
                        cx.notify();
                    });
                }))
                .child(ui_icon(icons::VIDEO, 13.0, fg))
                .child("Preview")
                .into_any_element()
        } else {
            div().into_any_element()
        };

        let body: AnyElement = if has_result {
            let sub = if holding {
                "These words have not been typed yet."
            } else {
                "Check the text in your field."
            };
            let words: AnyElement = match &self.review_editor {
                Some((editor, _)) => div()
                    .id("vf-review")
                    .debug_selector(|| "review-editor".into())
                    .flex_1()
                    .min_h(px(0.0))
                    // The editor pads its own text; line it up with the caption.
                    .mx(px(-12.0))
                    .child(
                        Textarea::new(editor)
                            .appearance(false)
                            .h(relative(1.0))
                            .aria_label("Transcript")
                            .text_size(px(20.0))
                            .font_weight(FontWeight::MEDIUM)
                            .line_height(px(27.0))
                            .text_color(rgb(WHITE)),
                    )
                    .into_any_element(),
                None => div()
                    .text_size(px(20.0))
                    .font_weight(FontWeight::MEDIUM)
                    .line_height(px(27.0))
                    .text_color(rgb(WHITE))
                    .child(SharedString::from(transcript))
                    .into_any_element(),
            };
            div()
                .flex()
                .flex_col()
                .w_full()
                .h_full()
                .px(px(18.0))
                .pt(px(47.0))
                .pb(px(16.0))
                .gap(px(10.0))
                .child(words)
                .child(
                    div()
                        .text_size(px(13.0))
                        .text_color(rgba(0xffffffad))
                        .child(sub),
                )
                .into_any_element()
        } else {
            // The live feed shows with or without a face in it, so the user can find the frame.
            let center_visual: AnyElement = match preview {
                Some(image) if phase == Phase::Recording => {
                    render_camera_preview(image, 142.0, 84.0, 20.0).into_any_element()
                }
                _ if has_preview && phase == Phase::Recording => {
                    render_stub_camera_preview(142.0, 84.0, 20.0).into_any_element()
                }
                _ => comilla_mark(84.0, if light { VERMILION } else { LEMON }).into_any_element(),
            };

            let caption: AnyElement = if active && (!transcript.is_empty() || !draft.is_empty()) {
                div()
                    .max_w(px(340.0))
                    .px(px(12.0))
                    .text_size(px(17.0))
                    .font_weight(FontWeight::MEDIUM)
                    .line_height(px(23.0))
                    .text_color(rgba(0xffffffa8))
                    .child(SharedString::from(if transcript.is_empty() {
                        draft
                    } else {
                        format!("{transcript} {draft}")
                    }))
                    .into_any_element()
            } else {
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_size(px(21.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(fg))
                            .child(SharedString::from(status)),
                    )
                    .child(
                        div()
                            .max_w(px(330.0))
                            .text_size(px(13.0))
                            .text_color(if light {
                                rgba(0x171616c7)
                            } else {
                                rgba(0xffffffc7)
                            })
                            .child(SharedString::from(hint)),
                    )
                    .into_any_element()
            };

            div()
                .w_full()
                .h_full()
                .flex()
                .flex_col()
                .items_center()
                .pt(px(37.0))
                .gap(px(14.0))
                .child(center_visual)
                .child(caption)
                .into_any_element()
        };

        div()
            .relative()
            .w_full()
            .h(px(208.0))
            .rounded(px(22.0))
            .overflow_hidden()
            .bg(rgb(bg))
            .when(!has_result, |d| d.child(dot_grid(light)))
            .child(body)
            .child(
                div()
                    .absolute()
                    .top(px(9.0))
                    .left(px(16.0))
                    .right(px(16.0))
                    .h(px(24.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(12.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(if light {
                        rgba(0x171616d6)
                    } else {
                        rgba(0xffffffd6)
                    })
                    .child(top_left)
                    .child(top_right),
            )
            .into_any_element()
    }

    fn render_controls(&self, cx: &mut Context<Self>) -> AnyElement {
        let pal = palette(cx);
        let (disabled, active_lang, languages, phrases_label, shortcuts) = {
            let s = self.state.read(cx);
            let p = s.phrases();
            (
                s.phase.is_active(),
                s.language(),
                s.languages.clone(),
                if p.enabled {
                    format!("{} active", p.lines.len())
                } else {
                    "Off".to_string()
                },
                s.shortcuts.clone(),
            )
        };

        let mut shortcut_items = div().flex().items_center().gap(px(14.0));
        for (idx, sc) in shortcuts.into_iter().enumerate() {
            let slot_id = sc.pref.id;
            let label = sc.pref.label;
            let enabled = sc.pref.enabled;
            let conflict = sc.conflict;
            shortcut_items = shortcut_items.child(if conflict {
                div()
                    .id(SharedString::from(format!("retry-sc-{idx}")))
                    .px(px(8.0))
                    .py(px(3.0))
                    .rounded(px(6.0))
                    .border_1()
                    .border_color(rgba(0xc9340044))
                    .bg(rgba(0xff694f14))
                    .text_size(px(11.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(rgb(pal.error))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let id = slot_id.clone();
                        this.state.update(cx, |st, cx| {
                            if let Some(s) = st.shortcuts.iter_mut().find(|x| x.pref.id == id) {
                                s.pref.enabled = true;
                            }
                            st.sync_shortcuts_to_store();
                            cx.notify();
                        });
                        (this.on_sync_shortcuts)(cx);
                    }))
                    .child(format!("Retry {label}"))
                    .into_any_element()
            } else {
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(pal.text))
                            .child(SharedString::from(label)),
                    )
                    .child(
                        Switch::new(SharedString::from(format!("sw-sc-{idx}")))
                            .checked(enabled)
                            .color(rgb(SWITCH_GREEN))
                            .on_click(cx.listener(move |this, checked, _, cx| {
                                if disabled {
                                    return;
                                }
                                let id = slot_id.clone();
                                let checked = *checked;
                                this.state.update(cx, |st, cx| {
                                    if let Some(s) =
                                        st.shortcuts.iter_mut().find(|x| x.pref.id == id)
                                    {
                                        s.pref.enabled = checked;
                                    }
                                    st.sync_shortcuts_to_store();
                                    cx.notify();
                                });
                                (this.on_sync_shortcuts)(cx);
                            })),
                    )
                    .into_any_element()
            });
        }

        div()
            .px(px(6.0))
            .py(px(11.0))
            .flex()
            .flex_col()
            .when(disabled, |d| d.opacity(0.55))
            .child(
                div()
                    .h(px(44.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(setting_label(pal, icons::GLOBE, "Language"))
                    .child(render_language_picker(
                        active_lang,
                        &languages,
                        disabled,
                        cx,
                        |this, lang, cx| {
                            this.state.update(cx, |st, cx| {
                                st.set_language(lang);
                                cx.notify();
                            });
                        },
                    )),
            )
            .child(div().h(px(1.0)).ml(px(30.0)).bg(pal.tint(0x14)))
            .child(
                div()
                    .id("row-phrases")
                    .h(px(43.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .rounded(px(8.0))
                    .when(!disabled, |d| {
                        d.cursor_pointer()
                            .hover(move |h| h.bg(pal.tint(0x08)))
                            .on_click(cx.listener(|this, _, w, cx| {
                                this.open_phrases(w, cx);
                            }))
                    })
                    .child(setting_label(pal, icons::QUOTE, "Saved phrases"))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .pr(px(4.0))
                            .text_size(px(13.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(rgb(pal.muted))
                            .child(SharedString::from(phrases_label))
                            .child(ui_icon(icons::CHEVRON_RIGHT, 12.0, pal.muted)),
                    ),
            )
            .child(div().h(px(1.0)).ml(px(30.0)).bg(pal.tint(0x14)))
            .child(
                div()
                    .h(px(43.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(setting_label(pal, icons::KEYBOARD, "Shortcuts"))
                    .child(shortcut_items),
            )
            .into_any_element()
    }

    fn render_actions(&self, cx: &mut Context<Self>) -> AnyElement {
        let p = palette(cx);
        let (phase, action) = {
            let s = self.state.read(cx);
            (s.phase.clone(), s.primary_action())
        };
        let show_cancel = matches!(phase, Phase::Recording | Phase::Reading);
        let is_recording = phase == Phase::Recording;
        let is_reading = action == PrimaryAction::Finishing;

        let label = action.title();
        let icon = match action {
            PrimaryAction::Cancel => Some(icons::CLOSE),
            PrimaryAction::Stop { .. } => Some(icons::STOP),
            PrimaryAction::Insert => Some(icons::TEXT_CURSOR),
            PrimaryAction::EnableTyping => Some(icons::KEYBOARD),
            PrimaryAction::SetUpCamera => Some(icons::VIDEO),
            PrimaryAction::Finishing | PrimaryAction::Start => None,
        };
        let dot = action == PrimaryAction::Start;

        let (pill_bg, pill_fg) = if is_recording {
            (CORAL, WHITE)
        } else {
            (p.pill_bg, p.pill_fg)
        };

        div()
            .flex()
            .items_center()
            .gap(px(10.0))
            .when(show_cancel, |el| {
                el.child(
                    div()
                        .id("btn-cancel")
                        .w(px(44.0))
                        .h(px(44.0))
                        .rounded_full()
                        .bg(p.tint(0x0d))
                        .flex()
                        .items_center()
                        .justify_center()
                        .flex_shrink_0()
                        .cursor_pointer()
                        .hover(move |d| d.bg(p.tint(0x18)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.update(cx, |st, cx| {
                                st.cancel();
                                cx.notify();
                            });
                        }))
                        .child(ui_icon(icons::CLOSE, 15.0, p.text)),
                )
            })
            .child(
                div()
                    .id("btn-primary")
                    .flex_1()
                    .h(px(46.0))
                    .rounded(px(23.0))
                    .bg(rgb(pill_bg))
                    .text_color(rgb(pill_fg))
                    .text_size(px(14.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap(px(9.0))
                    .when(!is_reading, |d| {
                        d.cursor_pointer()
                            .hover(|h| h.opacity(0.92))
                            .on_click(cx.listener(|this, _, window, cx| {
                                let hide = this.state.update(cx, |st, cx| {
                                    cx.notify();
                                    st.perform_primary(false)
                                });
                                if hide {
                                    crate::platform::hide_main_window(window);
                                }
                            }))
                    })
                    .when(is_reading, |d| d.opacity(0.75))
                    .when(dot, |d| {
                        d.child(div().w(px(10.0)).h(px(10.0)).rounded_full().bg(rgb(CORAL)))
                    })
                    .when_some(icon, |d, path| d.child(ui_icon(path, 14.0, pill_fg)))
                    .child(label),
            )
            .into_any_element()
    }
}

pub fn setting_label(p: Palette, icon: &'static str, title: &'static str) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap(px(10.0))
        .child(
            div()
                .w(px(20.0))
                .flex()
                .items_center()
                .justify_center()
                .child(ui_icon(icon, 15.0, p.muted)),
        )
        .child(
            div()
                .text_size(px(13.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(rgb(p.text))
                .child(title),
        )
}

pub fn render_language_picker<T: 'static>(
    active: Language,
    languages: &[Language],
    disabled: bool,
    cx: &mut Context<T>,
    on_select: impl Fn(&mut T, Language, &mut Context<T>) + Clone + 'static,
) -> impl IntoElement {
    let p = palette(cx);
    let mut row = div()
        .flex()
        .items_center()
        .gap(px(2.0))
        .p(px(2.0))
        .rounded(px(8.0))
        .bg(p.tint(0x0f));
    for &lang in languages {
        let is_on = active == lang;
        let cb = on_select.clone();
        row = row.child(
            div()
                .id(SharedString::from(format!("lang-{}", lang.key())))
                .px(px(10.0))
                .py(px(3.0))
                .rounded(px(6.0))
                .text_size(px(12.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(rgb(if is_on {
                    p.text
                } else {
                    p.unselected_segment_text
                }))
                .when(is_on, |d| d.bg(rgb(p.selected_segment)).shadow_sm())
                .when(!disabled, |d| {
                    d.cursor_pointer()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cb(this, lang, cx);
                        }))
                })
                .child(lang.title()),
        );
    }
    row
}

/// The live feed, cropped to fill the given shape.
pub fn render_camera_preview(
    image: Arc<RenderImage>,
    width: f32,
    height: f32,
    radius: f32,
) -> impl IntoElement {
    div()
        .debug_selector(|| "camera-preview".into())
        .w(px(width))
        .h(px(height))
        .child(
            img(image)
                .w(px(width))
                .h(px(height))
                .rounded(px(radius))
                .object_fit(ObjectFit::Cover),
        )
}

/// Stands in for the feed with the stub backends, which have no pictures.
pub fn render_stub_camera_preview(width: f32, height: f32, radius: f32) -> impl IntoElement {
    let face_size = (height * 0.66).round();
    let mouth_w = (face_size * 0.46).round();
    let mouth_h = (face_size * 0.21).round();
    div()
        .relative()
        .w(px(width))
        .h(px(height))
        .rounded(px(radius))
        .overflow_hidden()
        .bg(rgb(0x3a2a24))
        .border_1()
        .border_color(rgba(0xffffff2e))
        .flex()
        .items_center()
        .justify_center()
        .child(
            div()
                .w(px(face_size))
                .h(px(face_size))
                .rounded_full()
                .bg(rgb(0x7c5a47))
                .relative()
                .child(
                    div()
                        .absolute()
                        .left(px((face_size - mouth_w) / 2.0))
                        .top(px(face_size * 0.62))
                        .w(px(mouth_w))
                        .h(px(mouth_h))
                        .rounded_full()
                        .bg(rgb(0x2f1815)),
                ),
        )
}

impl Render for DashboardView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_review_editor(window, cx);
        let p = palette(cx);
        let (setup, sheet, model_setup) = {
            let s = self.state.read(cx);
            (s.setup, s.sheet, s.model_setup.clone())
        };
        let setup = setup.filter(|_| model_setup.is_none());
        let header = self.render_header(setup, cx);

        let content: AnyElement = if let Some(model) = &model_setup {
            render_model_setup(model, &self.model_focus, cx)
        } else if let Some(step) = setup {
            let state = self.state.clone();
            render_setup_body(&state, step, self.setup_word_count, cx)
        } else {
            let viewfinder = self.render_viewfinder(cx);
            let controls = self.render_controls(cx);
            let actions = self.render_actions(cx);
            div()
                .flex_1()
                .flex()
                .flex_col()
                .child(viewfinder)
                .child(controls)
                .child(actions)
                .child(
                    div()
                        .h(px(34.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(6.0))
                        .text_size(px(11.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(p.muted))
                        .child(ui_icon(icons::LOCK, 11.0, p.muted))
                        .child("On this Mac only  ·  No microphone"),
                )
                .into_any_element()
        };

        let options_menu = if self.options_open {
            Some(self.render_options_menu(cx))
        } else {
            None
        };

        let overlay: Option<AnyElement> = match sheet {
            Some(Sheet::Settings) => self.settings_draft.as_ref().map(|d| {
                let state = self.state.clone();
                render_settings_sheet(&state, d, cx)
            }),
            Some(Sheet::Phrases) => self.phrases_draft.as_ref().map(|d| {
                let state = self.state.clone();
                render_phrases_sheet(&state, d, cx)
            }),
            None => None,
        };

        div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(p.window))
            .text_color(rgb(p.text))
            .px(px(16.0))
            .pb(px(7.0))
            .child(header)
            .child(content)
            .when_some(options_menu, |el, menu| el.child(menu))
            .when_some(overlay, |el, sheet_el| el.child(sheet_el))
    }
}
