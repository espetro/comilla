use tray_icon::menu::accelerator::{Accelerator, Code as AccCode, Modifiers as AccMods};
use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};

use crate::state::{Phase, PrimaryAction};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ToggleDictation,
    OpenWindow,
    OpenPhrases,
    OpenSettings,
    OpenSetup,
    PreviewCamera,
    About,
    Quit,
}

const ID_TOGGLE: &str = "comilla.toggle";
const ID_OPEN: &str = "comilla.open";
const ID_PHRASES: &str = "comilla.phrases";
const ID_SETTINGS: &str = "comilla.settings";
const ID_SETUP: &str = "comilla.setup";
const ID_PREVIEW: &str = "comilla.preview";
const ID_ABOUT: &str = "comilla.about";
const ID_QUIT: &str = "comilla.quit";

pub struct TrayService {
    tray: Option<TrayIcon>,
    last_recording: bool,
    last_label: String,
    last_tooltip: String,
    toggle_item: MenuItem,
    phrases_item: MenuItem,
    settings_item: MenuItem,
    setup_item: MenuItem,
    preview_item: MenuItem,
}

impl TrayService {
    pub fn new() -> Self {
        let menu = Menu::new();
        let toggle_item = MenuItem::with_id(ID_TOGGLE, "Start dictation", true, None);
        let open_item = MenuItem::with_id(ID_OPEN, "Open Comilla", true, None);
        let phrases_item = MenuItem::with_id(ID_PHRASES, "Saved phrases…", true, None);
        let settings_accel = Accelerator::new(AccMods::META, AccCode::Comma);
        let settings_item =
            MenuItem::with_id(ID_SETTINGS, "Settings…", true, Some(settings_accel));
        let setup_item = MenuItem::with_id(ID_SETUP, "Setup…", true, None);
        let preview_item = MenuItem::with_id(ID_PREVIEW, "Preview camera", true, None);
        let about_item = MenuItem::with_id(ID_ABOUT, "About Comilla", true, None);
        let quit_accel = Accelerator::new(AccMods::META, AccCode::KeyQ);
        let quit_item = MenuItem::with_id(ID_QUIT, "Quit Comilla", true, Some(quit_accel));

        let _ = menu.append(&toggle_item);
        let _ = menu.append(&open_item);
        let _ = menu.append(&phrases_item);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&settings_item);
        let _ = menu.append(&setup_item);
        let _ = menu.append(&preview_item);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&about_item);
        let _ = menu.append(&quit_item);

        let icon = build_mark_icon(false);
        let mut builder = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("Comilla · Type with your lips")
            .with_autosave_name("Comilla");
        if let Some(icon) = icon {
            // Template icons follow the menu bar's appearance, which only macOS has.
            #[cfg(target_os = "macos")]
            {
                builder = builder.with_icon_templated(icon);
            }
            #[cfg(not(target_os = "macos"))]
            {
                builder = builder.with_icon(icon);
            }
        }
        let tray = builder.build().ok();

        Self {
            tray,
            last_recording: false,
            last_label: "Start dictation".into(),
            last_tooltip: "Comilla · Type with your lips".into(),
            toggle_item,
            phrases_item,
            settings_item,
            setup_item,
            preview_item,
        }
    }

    pub fn sync_state(
        &mut self,
        phase: &Phase,
        action: PrimaryAction,
        status: &str,
        can_configure: bool,
        can_preview: bool,
    ) {
        let recording = *phase == Phase::Recording;
        let label = action.title();
        if label != self.last_label {
            self.toggle_item.set_text(label);
            self.last_label = label.to_string();
        }
        // Stop and Cancel stay available; everything else needs setup and sheets out of the way.
        let toggle_enabled = match action {
            PrimaryAction::Finishing => false,
            PrimaryAction::Cancel | PrimaryAction::Stop { .. } => true,
            _ => can_configure,
        };
        self.toggle_item.set_enabled(toggle_enabled);
        self.phrases_item.set_enabled(can_configure);
        self.settings_item.set_enabled(can_configure);
        self.setup_item.set_enabled(can_configure);
        self.preview_item.set_enabled(can_preview);

        if recording != self.last_recording {
            self.last_recording = recording;
            if let Some(tray) = &self.tray {
                if let Some(icon) = build_mark_icon(recording) {
                    #[cfg(target_os = "macos")]
                    let _ = tray.set_icon_templated(Some(icon));
                    #[cfg(not(target_os = "macos"))]
                    let _ = tray.set_icon(Some(icon));
                }
            }
        }
        let tooltip = format!("Comilla · {status}");
        if tooltip != self.last_tooltip {
            self.last_tooltip = tooltip.clone();
            if let Some(tray) = &self.tray {
                let _ = tray.set_tooltip(Some(tooltip));
            }
        }
    }

    pub fn poll_actions(&self) -> Vec<TrayAction> {
        let mut actions = Vec::new();
        let rx = MenuEvent::receiver();
        while let Ok(ev) = rx.try_recv() {
            if let Some(action) = map_menu_id(&ev.id) {
                actions.push(action);
            }
        }
        actions
    }
}

fn map_menu_id(id: &MenuId) -> Option<TrayAction> {
    match id.0.as_str() {
        ID_TOGGLE => Some(TrayAction::ToggleDictation),
        ID_OPEN => Some(TrayAction::OpenWindow),
        ID_PHRASES => Some(TrayAction::OpenPhrases),
        ID_SETTINGS => Some(TrayAction::OpenSettings),
        ID_SETUP => Some(TrayAction::OpenSetup),
        ID_PREVIEW => Some(TrayAction::PreviewCamera),
        ID_ABOUT => Some(TrayAction::About),
        ID_QUIT => Some(TrayAction::Quit),
        _ => None,
    }
}

/// Rasterizes Comilla's menu-bar template icon (two quote marks + smile arc, or a solid recording
/// stop badge while active) into a 36×36 RGBA buffer for crisp @2x Retina rendering.
fn build_mark_icon(recording: bool) -> Option<Icon> {
    const N: usize = 36;
    let mut rgba = vec![0u8; N * N * 4];
    let put = |buf: &mut [u8], x: usize, y: usize, a: f32| {
        let alpha = (a.clamp(0.0, 1.0) * 255.0) as u8;
        let idx = (y * N + x) * 4;
        if alpha > buf[idx + 3] {
            buf[idx] = 0;
            buf[idx + 1] = 0;
            buf[idx + 2] = 0;
            buf[idx + 3] = alpha;
        }
    };

    for y in 0..N {
        for x in 0..N {
            let fx = x as f32 + 0.5;
            let fy = y as f32 + 0.5;
            if recording {
                let d = ((fx - 18.0).powi(2) + (fy - 18.0).powi(2)).sqrt();
                let ring = (14.5 - d).clamp(0.0, 1.0);
                let in_stop = fx >= 12.5 && fx <= 23.5 && fy >= 12.5 && fy <= 23.5;
                if in_stop {
                    continue;
                }
                if ring > 0.0 {
                    put(&mut rgba, x, y, ring);
                }
            } else {
                // Two rounded quotation dots (upper left/right)
                let d1 = ((fx - 10.5).powi(2) + (fy - 12.0).powi(2)).sqrt();
                let d2 = ((fx - 25.5).powi(2) + (fy - 12.0).powi(2)).sqrt();
                let q1 = (6.2 - d1).clamp(0.0, 1.0);
                let q2 = (6.2 - d2).clamp(0.0, 1.0);
                // Smile arc underneath
                let ds = ((fx - 18.0).powi(2) + (fy - 19.0).powi(2)).sqrt();
                let arc = if fy >= 22.0 && fx >= 5.5 && fx <= 30.5 {
                    (2.3 - (ds - 11.0).abs()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                // Quote tails
                let t1 = if fy >= 15.0 && fy <= 22.0 && fx >= 8.0 && fx <= 16.5 {
                    let target_x = 16.0 - (fy - 15.0) * 0.9;
                    (2.2 - (fx - target_x).abs()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let t2 = if fy >= 15.0 && fy <= 22.0 && fx >= 23.0 && fx <= 31.5 {
                    let target_x = 31.0 - (fy - 15.0) * 0.9;
                    (2.2 - (fx - target_x).abs()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let a = q1.max(q2).max(arc).max(t1).max(t2);
                if a > 0.0 {
                    put(&mut rgba, x, y, a);
                }
            }
        }
    }

    Icon::from_rgba(rgba, N as u32, N as u32).ok()
}
