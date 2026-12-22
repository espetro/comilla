//! Shared overlay chrome for Settings and Phrases.
//!
//! Backdrop padding uses [`SHEET_SAFE_TOP`] so the card sits below the macOS
//! traffic-light cluster. The card is a column: header and footer do not scroll;
//! only the body does.

use gpui_kit::{
    Div, InteractiveElement, IntoElement, ParentElement, Stateful, StatefulInteractiveElement,
    Styled, div, px, rgb, rgba,
};

use crate::theme::{Palette, SHEET_SAFE_BOTTOM, SHEET_SAFE_SIDES, SHEET_SAFE_TOP};

pub fn sheet_backdrop(id: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .absolute()
        .inset_0()
        .pt(px(SHEET_SAFE_TOP))
        .px(px(SHEET_SAFE_SIDES))
        .pb(px(SHEET_SAFE_BOTTOM))
        .bg(rgba(0x0000004d))
        .flex()
        .items_center()
        .justify_center()
}

pub fn sheet_card(p: Palette, id: &'static str, width: f32) -> Stateful<Div> {
    let selector = id.to_string();
    div()
        .id(id)
        .debug_selector(move || selector)
        .w(px(width))
        .max_h_full()
        .flex()
        .flex_col()
        .overflow_hidden()
        .rounded(px(16.0))
        .bg(rgb(p.sheet))
        .border_1()
        .border_color(p.tint(0x1f))
        .shadow_lg()
}

pub fn sheet_header(child: impl IntoElement) -> impl IntoElement {
    div()
        .flex_shrink_0()
        .px(px(22.0))
        .pt(px(20.0))
        .pb(px(8.0))
        .child(child)
}

pub fn sheet_body(id: &'static str, child: impl IntoElement) -> impl IntoElement {
    let selector = id.to_string();
    div()
        .id(id)
        .debug_selector(move || selector)
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .px(px(22.0))
        .child(child)
}

pub fn sheet_footer(p: Palette, id: &'static str, child: impl IntoElement) -> impl IntoElement {
    let selector = id.to_string();
    div()
        .id(id)
        .debug_selector(move || selector)
        .flex_shrink_0()
        .px(px(22.0))
        .pt(px(10.0))
        .pb(px(16.0))
        .border_t_1()
        .border_color(p.tint(0x17))
        .child(child)
}
