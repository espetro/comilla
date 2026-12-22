use gpui_kit::assets::Assets;
use gpui_kit::component::ActiveTheme;
use gpui_kit::{
    App, AssetSource, Bounds, IntoElement, Result, Rgba, SharedString, Styled, Svg, canvas, fill,
    point, px, rgb, rgba, size, svg,
};
use std::borrow::Cow;

// Exact brand tokens from docs/design/*.html and Sources/Comilla/ComillaMark.swift
pub const CORAL: u32 = 0xff694f;
pub const VERMILION: u32 = 0xeb240a;
pub const LEMON: u32 = 0xffe885;
pub const GRAPHITE: u32 = 0x171616;
pub const PAPER: u32 = 0xfaf9f7;
pub const WHITE: u32 = 0xffffff;
pub const MUTED: u32 = 0x6b6b70;
pub const ICON_MUTED: u32 = 0x8e8e93;
pub const SWITCH_GREEN: u32 = 0x34c759;
pub const ERROR_TEXT: u32 = 0xc93400;
pub const KEYCAP_BG: u32 = 0xe8e4de;
pub const KEYCAP_EDGE: u32 = 0xc9c4bc;

/// Appearance-dependent colors. Brand colors above do not change; these do.
/// Values follow `docs/design/dashboard-idle-dark.html` and the SwiftUI semantic colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    pub dark: bool,
    /// Window background (`Color(white: 0.145)` in dark).
    pub window: u32,
    pub text: u32,
    pub muted: u32,
    pub icon_muted: u32,
    pub disabled: u32,
    /// Sheet cards.
    pub sheet: u32,
    /// White controls, cards and the options menu.
    pub surface: u32,
    /// The primary capsule and default buttons.
    pub pill_bg: u32,
    pub pill_fg: u32,
    pub selected_segment: u32,
    pub unselected_segment_text: u32,
    pub error: u32,
    pub keycap_bg: u32,
    pub keycap_edge: u32,
}

impl Palette {
    pub const LIGHT: Palette = Palette {
        dark: false,
        window: PAPER,
        text: GRAPHITE,
        muted: MUTED,
        icon_muted: ICON_MUTED,
        disabled: 0xa1a1a6,
        sheet: PAPER,
        surface: WHITE,
        pill_bg: GRAPHITE,
        pill_fg: WHITE,
        selected_segment: WHITE,
        unselected_segment_text: MUTED,
        error: ERROR_TEXT,
        keycap_bg: KEYCAP_BG,
        keycap_edge: KEYCAP_EDGE,
    };

    pub const DARK: Palette = Palette {
        dark: true,
        window: 0x252525,
        text: WHITE,
        muted: 0xa8a8a8,
        icon_muted: ICON_MUTED,
        disabled: 0x6e6e72,
        sheet: 0x2c2c2e,
        surface: 0x3a3a3c,
        pill_bg: 0xf7f7f7,
        pill_fg: GRAPHITE,
        selected_segment: 0x59595b,
        unselected_segment_text: 0xb3b3b3,
        error: 0xff8a5c,
        keycap_bg: 0x48484a,
        keycap_edge: 0x1c1c1e,
    };

    pub fn for_dark(dark: bool) -> Self {
        if dark { Self::DARK } else { Self::LIGHT }
    }

    /// A hairline or hover wash: black over light surfaces, white over dark ones.
    pub fn tint(&self, alpha: u8) -> Rgba {
        let base: u32 = if self.dark { WHITE } else { 0 };
        rgba((base << 8) | u32::from(alpha))
    }

    /// Body text at reduced opacity.
    pub fn text_alpha(&self, alpha: u8) -> Rgba {
        rgba((self.text << 8) | u32::from(alpha))
    }
}

/// The palette for the current appearance. `gpui-component`'s theme is the single source of
/// truth, so switches, radios and the text area always agree with our own views.
pub fn palette(cx: &App) -> Palette {
    Palette::for_dark(cx.theme().is_dark())
}

pub const COMILLA_MARK_PATH: &str = "comilla/mark.svg";
const COMILLA_MARK_SVG: &[u8] = include_bytes!("../assets/ComillaMark.svg");

// Inline Lucide-compatible UI icons (16x16 / 24x24 viewBox) bundled in binary
const ICON_GLOBE_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M2 12h20"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>"#;
const ICON_QUOTES_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2H4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2h.75c0 2.25.25 4-2.75 4v2c0 1 0 1 1 1z"/><path d="M15 21c3 0 7-1 7-8V5c0-1.25-.757-2.017-2-2h-4c-1.25 0-2 .75-2 1.972V11c0 1.25.75 2 2 2h.75c0 2.25.25 4-2.75 4v2c0 1 0 1 1 1z"/></svg>"#;
const ICON_KEYBOARD_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M6 14h.01M18 14h.01M9 14h6"/></svg>"#;
const ICON_LOCK_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>"#;
const ICON_VIDEO_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m22 8-6 4 6 4V8Z"/><rect x="2" y="6" width="14" height="12" rx="2"/></svg>"#;
const ICON_VIDEO_OFF_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.66 6H14a2 2 0 0 1 2 2v2.5l5.248-3.062A.5.5 0 0 1 22 7.87v8.196"/><path d="M16 16a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h2"/><path d="m2 2 20 20"/></svg>"#;
const ICON_CHECK_CIRCLE_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m8.5 12.5 2.5 2.5 4.5-5"/></svg>"#;
const ICON_CURSOR_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v18M9 7h6M9 17h6"/></svg>"#;
const ICON_STOP_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>"#;
const ICON_CLOSE_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 6 6 18M6 6l12 12"/></svg>"#;
const ICON_CHEVRON_LEFT_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m15 18-6-6 6-6"/></svg>"#;
const ICON_CHEVRON_RIGHT_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m9 18 6-6-6-6"/></svg>"#;
const ICON_ELLIPSIS_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor"><circle cx="5" cy="12" r="1.7"/><circle cx="12" cy="12" r="1.7"/><circle cx="19" cy="12" r="1.7"/></svg>"#;
const ICON_ALERT_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4M12 17h.01"/></svg>"#;
const ICON_SEARCH_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/><path d="M8 11h6"/></svg>"#;
const ICON_ACCESSIBILITY_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="4.5" r="2"/><path d="M5 9h14M12 9v6l-3 5M12 15l3 5"/></svg>"#;
const ICON_ARROW_UP_RIGHT_SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17 17 7M7 7h10v10"/></svg>"#;

pub mod icons {
    pub const GLOBE: &str = "comilla/globe.svg";
    pub const QUOTES: &str = "comilla/quotes.svg";
    pub const KEYBOARD: &str = "comilla/keyboard.svg";
    pub const LOCK: &str = "comilla/lock.svg";
    pub const VIDEO: &str = "comilla/video.svg";
    pub const VIDEO_OFF: &str = "comilla/video_off.svg";
    pub const CHECK_CIRCLE: &str = "comilla/check_circle.svg";
    pub const CURSOR: &str = "comilla/cursor.svg";
    pub const STOP: &str = "comilla/stop.svg";
    pub const CLOSE: &str = "comilla/close.svg";
    pub const CHEVRON_LEFT: &str = "comilla/chevron_left.svg";
    pub const CHEVRON_RIGHT: &str = "comilla/chevron_right.svg";
    pub const ELLIPSIS: &str = "comilla/ellipsis.svg";
    pub const ALERT: &str = "comilla/alert.svg";
    pub const SEARCH: &str = "comilla/search.svg";
    pub const ACCESSIBILITY: &str = "comilla/accessibility.svg";
    pub const ARROW_UP_RIGHT: &str = "comilla/arrow_up_right.svg";
}

/// Asset source that exposes Comilla's brand mark and inline UI icons alongside `gpui-kit`'s
/// bundled Lucide icon assets.
pub struct ComillaAssets;

impl AssetSource for ComillaAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        let embedded: Option<&'static [u8]> = match path {
            COMILLA_MARK_PATH => Some(COMILLA_MARK_SVG),
            icons::GLOBE => Some(ICON_GLOBE_SVG),
            icons::QUOTES => Some(ICON_QUOTES_SVG),
            icons::KEYBOARD => Some(ICON_KEYBOARD_SVG),
            icons::LOCK => Some(ICON_LOCK_SVG),
            icons::VIDEO => Some(ICON_VIDEO_SVG),
            icons::VIDEO_OFF => Some(ICON_VIDEO_OFF_SVG),
            icons::CHECK_CIRCLE => Some(ICON_CHECK_CIRCLE_SVG),
            icons::CURSOR => Some(ICON_CURSOR_SVG),
            icons::STOP => Some(ICON_STOP_SVG),
            icons::CLOSE => Some(ICON_CLOSE_SVG),
            icons::CHEVRON_LEFT => Some(ICON_CHEVRON_LEFT_SVG),
            icons::CHEVRON_RIGHT => Some(ICON_CHEVRON_RIGHT_SVG),
            icons::ELLIPSIS => Some(ICON_ELLIPSIS_SVG),
            icons::ALERT => Some(ICON_ALERT_SVG),
            icons::SEARCH => Some(ICON_SEARCH_SVG),
            icons::ACCESSIBILITY => Some(ICON_ACCESSIBILITY_SVG),
            icons::ARROW_UP_RIGHT => Some(ICON_ARROW_UP_RIGHT_SVG),
            _ => None,
        };
        if let Some(bytes) = embedded {
            return Ok(Some(Cow::Borrowed(bytes)));
        }
        Assets.load(path)
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut items = Assets.list(path).unwrap_or_default();
        for name in [
            COMILLA_MARK_PATH,
            icons::GLOBE,
            icons::QUOTES,
            icons::KEYBOARD,
            icons::LOCK,
            icons::VIDEO,
            icons::VIDEO_OFF,
            icons::CHECK_CIRCLE,
            icons::CURSOR,
            icons::STOP,
            icons::CLOSE,
            icons::CHEVRON_LEFT,
            icons::CHEVRON_RIGHT,
            icons::ELLIPSIS,
            icons::ALERT,
            icons::SEARCH,
            icons::ACCESSIBILITY,
            icons::ARROW_UP_RIGHT,
        ] {
            if name.starts_with(path) {
                items.push(SharedString::from(name));
            }
        }
        Ok(items)
    }
}

pub fn comilla_mark(size_px: f32, color: u32) -> Svg {
    svg()
        .path(COMILLA_MARK_PATH)
        .w(px(size_px))
        .h(px(size_px))
        .text_color(rgb(color))
        .flex_shrink_0()
}

pub fn ui_icon(path: &'static str, size_px: f32, color: u32) -> Svg {
    svg()
        .path(path)
        .w(px(size_px))
        .h(px(size_px))
        .text_color(rgb(color))
        .flex_shrink_0()
}

/// Halftone dot-grid backdrop matching `ComillaBackdrop` in `Dashboard.swift`.
/// `light`: vermilion dots for a lemon field. Otherwise lemon dots for a graphite field.
/// Fills its (relatively positioned) parent; dots are centred at 40% of the height.
pub fn dot_grid(light: bool) -> impl IntoElement {
    let dot_rgb = if light { VERMILION } else { LEMON };
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            let center_x = bounds.origin.x + bounds.size.width / 2.0;
            let center_y = bounds.origin.y + bounds.size.height * 0.4;
            for (column, row, alpha) in dots() {
                let origin = point(
                    center_x + px(column as f32 * 8.0),
                    center_y + px(row as f32 * 8.0),
                );
                let color = rgba((dot_rgb << 8) | u32::from(alpha));
                window.paint_quad(
                    fill(Bounds::new(origin, size(px(1.5), px(1.5))), color)
                        .corner_radii(px(0.75)),
                );
            }
        },
    )
    .absolute()
    .inset_0()
    .size_full()
}

/// `(column, row, alpha)` for every visible dot, same falloff as the Swift canvas.
fn dots() -> impl Iterator<Item = (i32, i32, u8)> {
    (-24i32..=24).flat_map(|column| {
        (-6i32..=6).filter_map(move |row| {
            let radius = ((column as f32 / 23.0).powi(2) + (row as f32 / 6.0).powi(2)).sqrt();
            if radius >= 1.0 {
                return None;
            }
            let alpha = (1.0 - radius) * if column.abs() < 6 { 0.08 } else { 0.36 };
            Some((column, row, (alpha * 255.0) as u8))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_palette_uses_the_design_tokens() {
        let dark = Palette::for_dark(true);
        assert_eq!(dark.window, 0x252525);
        assert_eq!(dark.text, WHITE);
        // Idle dark capsule is Color(white: 0.97) with graphite text.
        assert_eq!((dark.pill_bg, dark.pill_fg), (0xf7f7f7, GRAPHITE));
        assert_eq!(Palette::for_dark(false).window, PAPER);
        assert_eq!(dark.tint(0x14), rgba(0xffffff14));
        assert_eq!(Palette::LIGHT.tint(0x14), rgba(0x00000014));
    }

    #[test]
    fn dot_grid_stays_inside_the_ellipse() {
        assert!(dots().count() > 300);
        assert!(dots().all(|(c, r, _)| c.abs() < 23 && r.abs() < 6));
    }
}
