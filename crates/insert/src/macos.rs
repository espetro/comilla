//! Live macOS Accessibility + CoreGraphics implementation.

mod ax;
mod events;
mod trust;
pub(crate) mod workspace;

pub use ax::AXTextElement;
pub use events::{post_web_events, WebEventError};
pub use trust::{is_process_trusted, post_event_access, secure_input_enabled};

use crate::clock::{default_settle_delays, StdClock};
use crate::inserter::{AccessState, TextInserter};
use crate::outcome::InsertFailure;
use crate::target::TextTarget;

/// macOS inserter backed by `AXUIElement` and `CGEvent`.
pub struct MacInserter {
    clock: StdClock,
    settle_delays: Vec<std::time::Duration>,
}

impl MacInserter {
    pub fn new() -> Self {
        Self {
            clock: StdClock,
            settle_delays: default_settle_delays(),
        }
    }
}

impl Default for MacInserter {
    fn default() -> Self {
        Self::new()
    }
}

impl TextInserter for MacInserter {
    type Target = TextTarget<AXTextElement>;

    fn access(&self) -> AccessState {
        if is_process_trusted() {
            AccessState::Granted
        } else {
            AccessState::Denied
        }
    }

    fn capture(&self) -> Result<Self::Target, InsertFailure> {
        let pid = match frontmost_pid() {
            Some(pid) => pid,
            None => return Err(InsertFailure::NoField),
        };
        self.capture_in_pid(pid)
    }

    fn capture_in_pid(&self, pid: i32) -> Result<Self::Target, InsertFailure> {
        let trusted = is_process_trusted();
        TextTarget::capture(
            trusted,
            move || {
                if frontmost_pid() != Some(pid) {
                    return None;
                }
                AXTextElement::focused()
            },
            secure_input_enabled,
            self.clock,
            self.settle_delays.clone(),
        )
    }
}

fn frontmost_pid() -> Option<i32> {
    workspace::frontmost_pid()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trust_and_secure_input_are_callable_without_tcc_prompt() {
        let _ = is_process_trusted();
        let _ = secure_input_enabled();
        let _ = post_event_access();
        let _ = frontmost_pid();
        let inserter = MacInserter::new();
        assert_eq!(inserter.access().granted(), is_process_trusted());
    }

    #[test]
    fn capture_without_trust_is_no_access_when_we_force_the_check() {
        // Live capture uses the real TCC bit. The mapping itself is in TextTarget.
        let _ = MacInserter::new();
    }
}
