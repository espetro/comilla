//! Process-wide permission and secure-input queries. None of these prompt.

#[link(name = "Carbon", kind = "framework")]
extern "C" {
    fn IsSecureEventInputEnabled() -> u8;
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightPostEventAccess() -> bool;
}

/// `AXIsProcessTrusted`. Does not show the TCC prompt.
pub fn is_process_trusted() -> bool {
    unsafe { accessibility_sys::AXIsProcessTrusted() }
}

/// `IsSecureEventInputEnabled`. Password fields and some SUDO prompts set this.
pub fn secure_input_enabled() -> bool {
    unsafe { IsSecureEventInputEnabled() != 0 }
}

/// `CGPreflightPostEventAccess` for the web-editor CGEvent path.
pub fn post_event_access() -> bool {
    unsafe { CGPreflightPostEventAccess() }
}
