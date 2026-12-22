//! Text insertion for Comilla.
//!
//! Swift `TextTarget` in `Sources/Comilla/MacIntegration.swift` is the spec:
//! refuse secure fields and secure input, verify the caret, settle with retries,
//! fall back to whole-value replace on plain fields, and type into web editors
//! with CGEvents. Failures keep the words pending. The inserter never presses
//! Return.
//!
//! Windows runs the same logic over UI Automation and types with `SendInput`.
//! Linux runs it over AT-SPI.
//!
//! Permission prompts cannot be automated. [`macos::is_process_trusted`] is
//! checkable without prompting. Live TCC tests are documented in README.md.

#[cfg(any(target_os = "linux", test))]
mod atspi_policy;
mod clock;
mod element;
mod inserter;
mod logic;
mod outcome;
mod target;
#[cfg(any(target_os = "windows", test))]
mod uia;

#[cfg(test)]
mod test_support;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(target_os = "macos")]
pub use macos::MacInserter;

#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(target_os = "windows")]
pub use windows::{WindowsInserter, WindowsTarget};

#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(target_os = "linux")]
pub use linux::{AtSpiInserter, AtSpiTarget};

pub use clock::{default_settle_delays, Clock, NullClock, StdClock, CAPTURE_RETRY};
pub use element::{
    selection_range, TextElement, AX_DOM_CLASS_LIST, AX_DOM_IDENTIFIER, AX_FOCUSED_APPLICATION,
    AX_FOCUSED_UI_ELEMENT, AX_MANUAL_ACCESSIBILITY, AX_ROLE, AX_SECURE_TEXT_FIELD,
    AX_SELECTED_TEXT, AX_SELECTED_TEXT_RANGE, AX_SUBROLE, AX_TEXT_AREA, AX_TEXT_FIELD, AX_VALUE,
};
pub use inserter::{AccessState, InsertTarget, TextInserter};
pub use logic::{
    can_replace_value, confirm_poll, confirm_timeout, contains_control, is_secure,
    is_terminal_input, is_usable, is_web_editor, replacing, spaced, text_ends_at, utf16_len,
    web_events_for, ConfirmPoll, TextRange, WebKeyStroke, WEB_UTF16_LIMIT, WEB_VIRTUAL_KEY,
    XTERM_UTF16_LIMIT, XTERM_VIRTUAL_KEY,
};
pub use outcome::{history_failure, InsertFailure, InsertOutcome};
pub use target::TextTarget;

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
mod stub {
    use crate::inserter::{AccessState, InsertTarget, TextInserter};
    use crate::outcome::{InsertFailure, InsertOutcome};

    /// Placeholder for platforms without an implementation.
    pub struct UnsupportedInserter;

    pub struct UnsupportedTarget;

    impl InsertTarget for UnsupportedTarget {
        fn insert(&mut self, _text: &str) -> InsertOutcome {
            InsertOutcome::Pending(InsertFailure::NoAccess)
        }
    }

    impl TextInserter for UnsupportedInserter {
        type Target = UnsupportedTarget;

        fn access(&self) -> AccessState {
            AccessState::Denied
        }

        fn capture(&self) -> Result<Self::Target, InsertFailure> {
            Err(InsertFailure::NoAccess)
        }

        fn capture_in_pid(&self, _pid: i32) -> Result<Self::Target, InsertFailure> {
            Err(InsertFailure::NoAccess)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn unsupported_inserter_denies_access() {
            let inserter = UnsupportedInserter;
            assert_eq!(inserter.access(), AccessState::Denied);
            assert!(matches!(inserter.capture(), Err(InsertFailure::NoAccess)));
            assert!(matches!(
                inserter.capture_in_pid(1),
                Err(InsertFailure::NoAccess)
            ));
            let mut target = UnsupportedTarget;
            assert_eq!(
                target.insert("hello"),
                InsertOutcome::Pending(InsertFailure::NoAccess)
            );
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
pub use stub::{UnsupportedInserter, UnsupportedTarget};
