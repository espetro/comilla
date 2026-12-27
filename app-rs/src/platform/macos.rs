use std::ptr::NonNull;
use std::rc::Rc;

use gpui_kit::Window;
use objc2::MainThreadMarker;
use objc2::rc::Retained;
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSColor, NSEvent, NSFloatingWindowLevel,
    NSScreen, NSView, NSWindow, NSWindowCollectionBehavior, NSWindowStyleMask, NSWorkspace,
    NSWorkspaceScreensDidSleepNotification, NSWorkspaceSessionDidResignActiveNotification,
    NSWorkspaceWillSleepNotification,
};
use objc2_foundation::{NSArray, NSNotification, NSPoint, NSString, NSURL};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrivacyPane {
    Camera,
    Accessibility,
}

fn ns_window_from_gpui(window: &Window) -> Option<Retained<NSWindow>> {
    let handle = HasWindowHandle::window_handle(window).ok()?;
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return None;
    };
    let view_ptr = appkit.ns_view.as_ptr() as *const NSView;
    if view_ptr.is_null() {
        return None;
    }
    unsafe { (*view_ptr).window() }
}

/// Configures the process as an accessory (menu-bar utility, equivalent to `LSUIElement = true`).
pub fn set_accessory_policy() {
    if let Some(mtm) = MainThreadMarker::new() {
        let app = NSApplication::sharedApplication(mtm);
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    }
}

pub fn is_app_active() -> bool {
    MainThreadMarker::new()
        .map(|mtm| NSApplication::sharedApplication(mtm).isActive())
        .unwrap_or(false)
}

#[allow(deprecated)]
pub fn activate_app() {
    if let Some(mtm) = MainThreadMarker::new() {
        let app = NSApplication::sharedApplication(mtm);
        app.activateIgnoringOtherApps(true);
    }
}

pub fn deactivate_app() {
    if let Some(mtm) = MainThreadMarker::new() {
        let app = NSApplication::sharedApplication(mtm);
        app.deactivate();
    }
}

/// Calls `asleep` when the Mac or its screens go to sleep, or the user session is switched
/// away, like `App.swift`. The observers live as long as the process.
pub fn observe_sleep(asleep: impl Fn() + 'static) {
    let asleep = Rc::new(asleep);
    let center = NSWorkspace::sharedWorkspace().notificationCenter();
    let names = unsafe {
        [
            NSWorkspaceWillSleepNotification,
            NSWorkspaceScreensDidSleepNotification,
            NSWorkspaceSessionDidResignActiveNotification,
        ]
    };
    for name in names {
        let asleep = asleep.clone();
        let block = block2::RcBlock::new(move |_: NonNull<NSNotification>| asleep());
        // With no queue the block runs where the notification is posted: the main thread.
        unsafe {
            center.addObserverForName_object_queue_usingBlock(Some(name), None, None, &block);
        }
    }
}

pub fn show_about_panel() {
    if let Some(mtm) = MainThreadMarker::new() {
        let app = NSApplication::sharedApplication(mtm);
        app.orderFrontStandardAboutPanel(None);
    }
}

/// `IsSecureEventInputEnabled`: secure input (a password field, a SUDO prompt)
/// is on, so dictated text must not be recorded.
pub fn secure_input_enabled() -> bool {
    comilla_insert::macos::secure_input_enabled()
}

/// `AXIsProcessTrustedWithOptions` with the prompt flag, the first half of
/// `Dictation.openSettings` in the Swift app. Only prompts while untrusted.
pub fn prompt_accessibility_trust() {
    use core_foundation::base::TCFType;
    use core_foundation::boolean::CFBoolean;
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::string::CFString;

    let key = CFString::new("AXTrustedCheckOptionPrompt");
    let options = CFDictionary::from_CFType_pairs(&[(
        key.as_CFType(),
        CFBoolean::true_value().as_CFType(),
    )]);
    unsafe {
        accessibility_sys::AXIsProcessTrustedWithOptions(options.as_concrete_TypeRef());
    }
}

pub fn open_privacy_settings(pane: PrivacyPane) {
    let suffix = match pane {
        PrivacyPane::Camera => "Camera",
        PrivacyPane::Accessibility => "Accessibility",
    };
    let raw = format!("x-apple.systempreferences:com.apple.preference.security?Privacy_{suffix}");
    let ns_str = NSString::from_str(&raw);
    if let Some(url) = NSURL::URLWithString(&ns_str) {
        let ws = NSWorkspace::sharedWorkspace();
        ws.openURL(&url);
    }
}

pub fn reveal_current_app() {
    if let Ok(exe) = std::env::current_exe() {
        // Walk up to `.app` bundle if running from one; otherwise reveal executable.
        let target = exe
            .ancestors()
            .find(|p| p.extension().and_then(|e| e.to_str()) == Some("app"))
            .unwrap_or(&exe);
        let ns_str = NSString::from_str(&target.to_string_lossy());
        let url = NSURL::fileURLWithPath(&ns_str);
        let arr = NSArray::from_retained_slice(&[url]);
        let ws = NSWorkspace::sharedWorkspace();
        ws.activateFileViewerSelectingURLs(&arr);
    }
}

/// Applies Comilla's `App.swift` floating HUD treatment to a GPUI popup window:
/// - `level = NSFloatingWindowLevel`
/// - `collectionBehavior = [CanJoinAllSpaces, FullScreenAuxiliary, Transient, IgnoresCycle]`
/// - `styleMask |= NonactivatingPanel`
/// - `backgroundColor = clear`, `isOpaque = false`, `hasShadow = false`, `hidesOnDeactivate = false`
pub fn configure_hud_window(window: &Window, width: f64, height: f64) {
    let Some(ns_win) = ns_window_from_gpui(window) else {
        return;
    };
    let clear = NSColor::clearColor();
    ns_win.setBackgroundColor(Some(&clear));
    ns_win.setOpaque(false);
    ns_win.setHasShadow(false);
    ns_win.setHidesOnDeactivate(false);
    ns_win.setLevel(NSFloatingWindowLevel);
    ns_win.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Transient
            | NSWindowCollectionBehavior::IgnoresCycle,
    );
    let mask = ns_win.styleMask();
    ns_win.setStyleMask(mask | NSWindowStyleMask::NonactivatingPanel);
    position_hud_on_active_screen(&ns_win, width, height);
}

fn position_hud_on_active_screen(ns_win: &NSWindow, width: f64, height: f64) {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let mouse = NSEvent::mouseLocation();
    let screens = NSScreen::screens(mtm);
    let mut chosen: Option<Retained<NSScreen>> = None;
    for screen in screens.iter() {
        let f = screen.frame();
        let inside_x = mouse.x >= f.origin.x && mouse.x <= f.origin.x + f.size.width;
        let inside_y = mouse.y >= f.origin.y && mouse.y <= f.origin.y + f.size.height;
        if inside_x && inside_y {
            chosen = Some(screen);
            break;
        }
    }
    let Some(screen) = chosen.or_else(|| NSScreen::mainScreen(mtm)) else {
        return;
    };
    let vf = screen.visibleFrame();
    let x = vf.origin.x + (vf.size.width - width) / 2.0;
    let y = vf.origin.y + 28.0;
    let _ = height;
    ns_win.setFrameOrigin(NSPoint::new(x, y));
}

pub fn show_hud_window(window: &Window, width: f64, height: f64) {
    let Some(ns_win) = ns_window_from_gpui(window) else {
        return;
    };
    position_hud_on_active_screen(&ns_win, width, height);
    ns_win.orderFrontRegardless();
}

pub fn hide_hud_window(window: &Window) {
    if let Some(ns_win) = ns_window_from_gpui(window) {
        ns_win.orderOut(None);
    }
}

pub fn show_main_window(window: &Window) {
    if let Some(ns_win) = ns_window_from_gpui(window) {
        activate_app();
        ns_win.makeKeyAndOrderFront(None);
    }
}

pub fn hide_main_window(window: &Window) {
    if let Some(ns_win) = ns_window_from_gpui(window) {
        ns_win.orderOut(None);
        deactivate_app();
    }
}

pub fn is_window_visible(window: &Window) -> bool {
    ns_window_from_gpui(window)
        .map(|w| w.isVisible())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn sleep_and_session_notifications_are_observed() {
        let count = Rc::new(Cell::new(0));
        let seen = count.clone();
        observe_sleep(move || seen.set(seen.get() + 1));
        let center = NSWorkspace::sharedWorkspace().notificationCenter();
        // Posted to this process only; nothing actually sleeps.
        unsafe {
            for name in [
                NSWorkspaceWillSleepNotification,
                NSWorkspaceScreensDidSleepNotification,
                NSWorkspaceSessionDidResignActiveNotification,
            ] {
                center.postNotificationName_object(name, None);
            }
        }
        assert_eq!(count.get(), 3);
    }
}
