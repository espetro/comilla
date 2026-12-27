//! Live Linux implementation over AT-SPI, the accessibility bus.
//!
//! The decisions are in `crate::atspi_policy`; this module only makes the calls.

mod node;

use std::rc::Rc;

use crate::atspi_policy::AtSpiElement;
use crate::clock::{default_settle_delays, StdClock};
use crate::inserter::{AccessState, InsertTarget, TextInserter};
use crate::outcome::{InsertFailure, InsertOutcome};
use crate::target::TextTarget;

/// The captured field.
pub struct AtSpiTarget(TextTarget<AtSpiElement<node::BusNode>>);

impl InsertTarget for AtSpiTarget {
    fn insert(&mut self, text: &str) -> InsertOutcome {
        self.0.insert(text)
    }
}

/// Linux inserter. There is no permission to grant, but the accessibility bus
/// must be running and the target app must expose itself on it.
///
/// The calls block. Do not call them from inside an async runtime.
pub struct AtSpiInserter {
    clock: StdClock,
    settle_delays: Vec<std::time::Duration>,
}

impl AtSpiInserter {
    pub fn new() -> Self {
        Self {
            clock: StdClock,
            settle_delays: default_settle_delays(),
        }
    }
}

impl Default for AtSpiInserter {
    fn default() -> Self {
        Self::new()
    }
}

impl TextInserter for AtSpiInserter {
    type Target = AtSpiTarget;

    fn access(&self) -> AccessState {
        if node::Bus::connect().is_some() {
            AccessState::Granted
        } else {
            AccessState::Denied
        }
    }

    fn capture(&self) -> Result<Self::Target, InsertFailure> {
        let bus = node::Bus::connect().ok_or(InsertFailure::NoAccess)?;
        let pid = bus.focused().and_then(|node| node.pid());
        self.capture_in(bus, pid.ok_or(InsertFailure::NoField)?)
    }

    fn capture_in_pid(&self, pid: i32) -> Result<Self::Target, InsertFailure> {
        let bus = node::Bus::connect().ok_or(InsertFailure::NoAccess)?;
        self.capture_in(bus, pid)
    }
}

impl AtSpiInserter {
    fn capture_in(&self, bus: Rc<node::Bus>, pid: i32) -> Result<AtSpiTarget, InsertFailure> {
        TextTarget::capture(
            true,
            move || {
                bus.focused()
                    .filter(|node| node.pid() == Some(pid))
                    .map(AtSpiElement)
            },
            // There is no system-wide secure input state. The element's role
            // and text are checked before every write.
            || false,
            self.clock,
            self.settle_delays.clone(),
        )
        .map(AtSpiTarget)
    }
}
