#[cfg(target_os = "macos")]
mod macos;

#[cfg(target_os = "macos")]
pub use macos::*;

#[cfg(not(target_os = "macos"))]
mod stub {
    use gpui_kit::Window;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PrivacyPane {
        Camera,
        Accessibility,
    }

    pub fn set_accessory_policy() {}
    pub fn is_app_active() -> bool {
        true
    }
    pub fn secure_input_enabled() -> bool {
        false
    }
    pub fn prompt_accessibility_trust() {}
    pub fn activate_app() {}
    pub fn deactivate_app() {}
    /// No sleep notice on these platforms; the dictation watchdog ends a dictation whose camera
    /// stops.
    pub fn observe_sleep(_asleep: impl Fn() + 'static) {}
    pub fn show_about_panel() {}
    pub fn open_privacy_settings(_pane: PrivacyPane) {}
    pub fn reveal_current_app() {}
    pub fn configure_hud_window(_window: &Window, _width: f64, _height: f64) {}
    pub fn show_hud_window(_window: &Window, _width: f64, _height: f64) {}
    pub fn hide_hud_window(_window: &Window) {}
    pub fn show_main_window(_window: &Window) {}
    pub fn hide_main_window(_window: &Window) {}
    pub fn is_window_visible(_window: &Window) -> bool {
        true
    }
}

#[cfg(not(target_os = "macos"))]
pub use stub::*;
