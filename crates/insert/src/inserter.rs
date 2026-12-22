//! Platform trait: capture the focused field, then insert with verification.

use crate::outcome::{InsertFailure, InsertOutcome};
use crate::target::TextTarget;

/// Permission state that can be queried without prompting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessState {
    Granted,
    Denied,
}

impl AccessState {
    pub fn granted(self) -> bool {
        matches!(self, Self::Granted)
    }
}

/// One captured field that can receive successive chunks.
pub trait InsertTarget {
    fn insert(&mut self, text: &str) -> InsertOutcome;
}

impl<E: crate::element::TextElement + 'static> InsertTarget for TextTarget<E> {
    fn insert(&mut self, text: &str) -> InsertOutcome {
        TextTarget::insert(self, text)
    }
}

/// Platform text insertion. macOS implements this with Accessibility.
///
/// Capture once at the start of dictation. Insert each chunk into that same
/// target. On [`InsertOutcome::Pending`], keep the words and do not follow a
/// change of focus. Never press Return.
pub trait TextInserter {
    type Target: InsertTarget;

    fn access(&self) -> AccessState;

    /// Capture the focused editable field of the frontmost app.
    fn capture(&self) -> Result<Self::Target, InsertFailure>;

    /// Capture only if that process is still frontmost. Port of
    /// `TextTarget.capture(in:)`.
    fn capture_in_pid(&self, pid: i32) -> Result<Self::Target, InsertFailure>;
}
