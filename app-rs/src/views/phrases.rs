use gpui_kit::component::input::{Textarea, TextareaState};
use gpui_kit::component::switch::Switch;
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    AnyElement, AppContext, Context, Entity, FontWeight, InteractiveElement, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};

use crate::state::DictationState;
use crate::store::{Language, PhraseList};
use crate::theme::{SWITCH_GREEN, palette};
use crate::views::dashboard::DashboardView;

pub struct PhrasesDraft {
    pub editor: Entity<TextareaState>,
    pub enabled: bool,
}

impl PhrasesDraft {
    pub fn open(
        lang: Language,
        list: PhraseList,
        window: &mut Window,
        cx: &mut Context<DashboardView>,
    ) -> Self {
        let initial_text = list.to_text();
        let placeholder = lang.phrase_placeholder();
        let editor = cx.new(|cx| {
            TextareaState::new(window, cx)
                .rows(6)
                .default_value(initial_text)
                .placeholder(placeholder)
        });
        let enabled = list.enabled || list.lines.is_empty();
        Self {
            editor,
            enabled,
        }
    }
}

pub fn render_phrases_sheet(
    state: &Entity<DictationState>,
    draft: &PhrasesDraft,
    cx: &mut Context<DashboardView>,
) -> AnyElement {
    let p = palette(cx);
    let lang = state.read(cx).language();
    let raw_text = draft.editor.read(cx).value().to_string();
    let candidate = PhraseList::from_text(&raw_text, draft.enabled);
    let problem = candidate.validate(lang);
    let line_count = candidate.lines.len();
    let is_empty = candidate.lines.is_empty();
    let can_save = problem.is_none();

    let body = div()
        .h(px(148.0))
        .rounded(px(10.0))
        .border_1()
        .border_color(p.tint(0x1a))
        .bg(rgb(p.surface))
        .overflow_hidden()
        .child(Textarea::new(&draft.editor));

    div()
        .id("phrases-backdrop")
        .absolute()
        .inset_0()
        .bg(rgba(0x0000004d))
        .flex()
        .items_center()
        .justify_center()
        .p(px(12.0))
        .child(
            div()
                .id("phrases-card")
                .w(px(368.0))
                .rounded(px(16.0))
                .bg(rgb(p.sheet))
                .border_1()
                .border_color(p.tint(0x1f))
                .shadow_lg()
                .p(px(22.0))
                .flex()
                .flex_col()
                .gap(px(14.0))
                // Header
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(20.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(rgb(p.text))
                                .child("Saved phrases"),
                        )
                        .child(
                            div()
                                .text_size(px(13.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(p.muted))
                                .child(lang.title()),
                        ),
                )
                .child(
                    div()
                        .text_size(px(13.0))
                        .line_height(px(18.0))
                        .text_color(p.text_alpha(0xd1))
                        .child("Enter one phrase per line. Keep each one under ten seconds. Pause between phrases when you dictate."),
                )
                .child(body)
                // Validation + count row
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(13.0))
                        .child(
                            div()
                                .text_color(if problem.is_some() {
                                    rgb(p.error)
                                } else {
                                    rgb(p.muted)
                                })
                                .child(SharedString::from(
                                    problem.unwrap_or_else(|| "Saved on this Mac only.".into()),
                                )),
                        )
                        .child(
                            div()
                                .text_color(rgb(p.muted))
                                .child(format!("{line_count} / {}", PhraseList::MAX_LINES)),
                        ),
                )
                // Match-only toggle
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(13.0))
                                .text_color(rgb(if is_empty { p.muted } else { p.text }))
                                .child("Match only these phrases"),
                        )
                        .child(
                            Switch::new("phr-match-only")
                                .checked(draft.enabled && !is_empty)
                                .color(rgb(SWITCH_GREEN))
                                .on_click(cx.listener(|this, checked, _, cx| {
                                    if let Some(d) = this.phrases_draft.as_mut() {
                                        d.enabled = *checked;
                                    }
                                    cx.notify();
                                })),
                        ),
                )
                .child(
                    div()
                        .text_size(px(13.0))
                        .text_color(rgb(p.muted))
                        .child("Turn this off to dictate other words."),
                )
                // Footer
                .child(
                    div()
                        .pt(px(4.0))
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .id("phr-clear")
                                .px(px(12.0))
                                .py(px(5.0))
                                .rounded(px(6.0))
                                .bg(rgb(p.surface))
                                .border_1()
                                .border_color(p.tint(0x26))
                                .text_size(px(13.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(if raw_text.is_empty() { p.muted } else { p.text }))
                                .when(!raw_text.is_empty(), |d| {
                                    d.cursor_pointer().on_click(cx.listener(|this, _, w, cx| {
                                        if let Some(d) = this.phrases_draft.as_ref() {
                                            d.editor.update(cx, |ed, cx| ed.set_value("", w, cx));
                                        }
                                        cx.notify();
                                    }))
                                })
                                .child("Clear"),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .id("phr-cancel")
                                        .px(px(14.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .bg(rgb(p.surface))
                                        .border_1()
                                        .border_color(p.tint(0x26))
                                        .text_size(px(13.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(p.text))
                                        .cursor_pointer()
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.phrases_draft = None;
                                            this.state.update(cx, |st, cx| {
                                                st.close_sheet();
                                                cx.notify();
                                            });
                                        }))
                                        .child("Cancel"),
                                )
                                .child(
                                    div()
                                        .id("phr-save")
                                        .px(px(16.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .bg(rgb(p.pill_bg))
                                        .text_size(px(13.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(p.pill_fg))
                                        .when(!can_save, |d| d.opacity(0.45))
                                        .when(can_save, |d| {
                                            d.cursor_pointer().on_click(cx.listener(
                                                move |this, _, _, cx| {
                                                    let Some(d) = this.phrases_draft.take() else {
                                                        return;
                                                    };
                                                    let text =
                                                        d.editor.read(cx).value().to_string();
                                                    let list = PhraseList::from_text(&text, d.enabled);
                                                    this.state.update(cx, |st, cx| {
                                                        st.save_phrases(list);
                                                        st.close_sheet();
                                                        cx.notify();
                                                    });
                                                },
                                            ))
                                        })
                                        .child("Save"),
                                ),
                        ),
                ),
        )
        .into_any_element()
}
