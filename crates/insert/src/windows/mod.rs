//! Live Windows implementation: UI Automation to read, `SendInput` to type.
//!
//! The decisions are in `crate::uia`; this module only makes the calls.

mod node;

use crate::clock::{default_settle_delays, StdClock};
use crate::inserter::{AccessState, InsertTarget, TextInserter};
use crate::outcome::{InsertFailure, InsertOutcome};
use crate::target::TextTarget;
use crate::uia::UiaElement;

/// The captured field.
pub struct WindowsTarget(TextTarget<UiaElement<node::ComNode>>);

impl InsertTarget for WindowsTarget {
    fn insert(&mut self, text: &str) -> InsertOutcome {
        self.0.insert(text)
    }
}

/// Windows inserter. There is no permission to grant. A process cannot reach
/// windows of a higher integrity level, such as an elevated terminal.
pub struct WindowsInserter {
    clock: StdClock,
    settle_delays: Vec<std::time::Duration>,
}

impl WindowsInserter {
    pub fn new() -> Self {
        Self {
            clock: StdClock,
            settle_delays: default_settle_delays(),
        }
    }
}

impl Default for WindowsInserter {
    fn default() -> Self {
        Self::new()
    }
}

impl TextInserter for WindowsInserter {
    type Target = WindowsTarget;

    fn access(&self) -> AccessState {
        if node::automation().is_some() {
            AccessState::Granted
        } else {
            AccessState::Denied
        }
    }

    fn capture(&self) -> Result<Self::Target, InsertFailure> {
        let pid = node::foreground_pid().ok_or(InsertFailure::NoField)?;
        self.capture_in_pid(pid)
    }

    fn capture_in_pid(&self, pid: i32) -> Result<Self::Target, InsertFailure> {
        let Some(automation) = node::automation() else {
            return Err(InsertFailure::NoAccess);
        };
        TextTarget::capture(
            true,
            move || {
                if node::foreground_pid() != Some(pid) {
                    return None;
                }
                node::ComNode::focused(&automation).map(UiaElement)
            },
            // Windows has no query like `IsSecureEventInputEnabled`. The
            // element's IsPassword is checked before every write.
            || false,
            self.clock,
            self.settle_delays.clone(),
        )
        .map(WindowsTarget)
    }
}
