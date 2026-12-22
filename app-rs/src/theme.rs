use gpui_kit::assets::Assets;
use gpui_kit::component::ActiveTheme;
use gpui_kit::{
    App, AssetSource, Bounds, IntoElement, Result, Rgba, SharedString, Styled, Svg, Transformation,
    canvas, fill, point, px, radians, rgb, rgba, size, svg,
};
use std::borrow::Cow;

gpui_kit::assets::icon_assets!(
    ComillaLucide,
    [
        Accessibility,
        Keyboard,
        Lock,
        Quote,
        TextCursor,
        Video,
        VideoOff
    ]
);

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

/// Overlay inset so sheet cards clear macOS traffic lights.
/// Lights sit at (12, 12) (`main.rs` `TitlebarOptions`); the cluster is about 70×28 pt,
/// so 12 + 28 = 40 pt from the top of the window. Windows and Linux draw OS chrome
/// outside the content view, so this is extra padding on those platforms, not a gap
/// under a titlebar. GPUI does not expose a content safe-area on desktop.
pub const SHEET_SAFE_TOP: f32 = 40.0;
pub const SHEET_SAFE_SIDES: f32 = 12.0;
pub const SHEET_SAFE_BOTTOM: f32 = 12.0;

/// Lucide paths from gpui-kit. Names in the default 101-icon component bundle
/// load through `Assets`; the rest are selected with `icon_assets!` above.
/// Enumerated against `gpui-kit-assets` 1.1.0 `default-icons.txt` and `assets/icons/`.
pub mod icons {
    pub const GLOBE: &str = "icons/globe.svg";
    pub const QUOTE: &str = "icons/quote.svg";
    pub const KEYBOARD: &str = "icons/keyboard.svg";
    pub const LOCK: &str = "icons/lock.svg";
    pub const VIDEO: &str = "icons/video.svg";
    pub const VIDEO_OFF: &str = "icons/video-off.svg";
    pub const CHECK_CIRCLE: &str = "icons/circle-check.svg";
    pub const TEXT_CURSOR: &str = "icons/text-cursor.svg";
    pub const STOP: &str = "icons/square.svg";
    pub const CLOSE: &str = "icons/close.svg";
    pub const CHEVRON_LEFT: &str = "icons/chevron-left.svg";
    pub const CHEVRON_RIGHT: &str = "icons/chevron-right.svg";
    pub const CHEVRON_DOWN: &str = "icons/chevron-down.svg";
    pub const ELLIPSIS: &str = "icons/ellipsis.svg";
    pub const SEARCH: &str = "icons/search.svg";
    pub const ACCESSIBILITY: &str = "icons/accessibility.svg";
    pub const EXTERNAL_LINK: &str = "icons/external-link.svg";

    #[cfg(test)]
    pub const ALL: &[&str] = &[
        GLOBE,
        QUOTE,
        KEYBOARD,
        LOCK,
        VIDEO,
        VIDEO_OFF,
        CHECK_CIRCLE,
        TEXT_CURSOR,
        STOP,
        CLOSE,
        CHEVRON_LEFT,
        CHEVRON_RIGHT,
        CHEVRON_DOWN,
        ELLIPSIS,
        SEARCH,
        ACCESSIBILITY,
        EXTERNAL_LINK,
    ];
}

/// Brand mark plus selected Lucide extras, falling back to gpui-kit's default 101 icons.
pub struct ComillaAssets;

impl AssetSource for ComillaAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if path == COMILLA_MARK_PATH {
            return Ok(Some(Cow::Borrowed(COMILLA_MARK_SVG)));
        }
        if let Some(bytes) = ComillaLucide.load(path)? {
            return Ok(Some(bytes));
        }
        Assets.load(path)
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut items = Assets.list(path).unwrap_or_default();
        items.extend(ComillaLucide.list(path).unwrap_or_default());
        if COMILLA_MARK_PATH.starts_with(path) {
            items.push(SharedString::from(COMILLA_MARK_PATH));
        }
        items.sort();
        items.dedup();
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

pub fn ui_icon_rotated(path: &'static str, size_px: f32, color: u32, degrees: f32) -> Svg {
    ui_icon(path, size_px, color)
        .with_transformation(Transformation::rotate(radians(degrees.to_radians())))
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
                    fill(Bounds::new(origin, size(px(1.5), px(1.5))), color).corner_radii(px(0.75)),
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

    #[test]
    fn lucide_ui_icons_load_without_panic() {
        let source = ComillaAssets;
        for path in icons::ALL {
            let bytes = source
                .load(path)
                .unwrap_or_else(|e| panic!("{path}: {e}"))
                .unwrap_or_else(|| panic!("{path} missing from ComillaAssets"));
            let head = std::str::from_utf8(&bytes[..bytes.len().min(64)]).unwrap_or("");
            assert!(
                head.contains("<svg") || head.contains("<?xml"),
                "{path} is not svg: {head:?}"
            );
        }
        assert!(source.load(COMILLA_MARK_PATH).unwrap().is_some());
        assert!(
            source.load(icons::KEYBOARD).unwrap().is_some(),
            "keyboard is a selected extra, not in the default 101"
        );
        let listed = source.list("icons/keyboard").unwrap();
        assert!(listed.iter().any(|n| n.as_ref() == icons::KEYBOARD));
    }

    #[test]
    fn sheet_safe_top_clears_the_traffic_light_cluster() {
        // 12 pt origin + ~28 pt cluster height.
        assert!(SHEET_SAFE_TOP >= 40.0);
        assert!(SHEET_SAFE_SIDES >= 12.0);
    }
}
