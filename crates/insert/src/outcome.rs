//! Insert outcomes and the pending-text failure reasons.
//!
//! `as_str` matches `History.InsertFailure` in `Sources/Comilla/History.swift`
//! (`no_access`, `no_field`, `rejected`) for the three cases that exist there.
//! `RejectedSecure` is extra: Swift `TextTarget.capture` returns nil for a
//! secure field, and `Dictation.insertFailure(hadField:)` then records
//! `no_field`. Callers that want that coarse mapping can use
//! [`InsertFailure::as_history_str`].

use std::fmt;

/// Result of one insert attempt. Failures keep the words pending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertOutcome {
    Inserted,
    Pending(InsertFailure),
}

impl InsertOutcome {
    pub fn inserted(self) -> bool {
        matches!(self, Self::Inserted)
    }
}

/// Why the words stayed in Comilla instead of reaching a field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InsertFailure {
    /// Accessibility (or the platform equivalent) is off. History: `no_access`.
    NoAccess,
    /// No focused editable field. History: `no_field`.
    NoField,
    /// A field was captured, then a write was refused or could not be verified.
    /// History: `rejected`.
    Rejected,
    /// Password field or secure keyboard input. Distinct from [`Self::NoField`].
    RejectedSecure,
}

impl InsertFailure {
    /// Detailed reason string. `RejectedSecure` is `rejected_secure`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoAccess => "no_access",
            Self::NoField => "no_field",
            Self::Rejected => "rejected",
            Self::RejectedSecure => "rejected_secure",
        }
    }

    /// Coarse keys matching `History.InsertFailure` from PR #26.
    ///
    /// `RejectedSecure` maps to `rejected` rather than Swift's capture-nil
    /// `no_field`, because the field existed and was refused.
    pub const fn as_history_str(self) -> &'static str {
        match self {
            Self::NoAccess => "no_access",
            Self::NoField => "no_field",
            Self::Rejected | Self::RejectedSecure => "rejected",
        }
    }
}

impl fmt::Display for InsertFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Maps a failed insert the way `Dictation.insertFailure(hadField:)` does.
pub fn history_failure(trusted: bool, had_field: bool) -> InsertFailure {
    if !trusted {
        InsertFailure::NoAccess
    } else if had_field {
        InsertFailure::Rejected
    } else {
        InsertFailure::NoField
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_strings_match_swift_enum() {
        assert_eq!(InsertFailure::NoAccess.as_str(), "no_access");
        assert_eq!(InsertFailure::NoField.as_str(), "no_field");
        assert_eq!(InsertFailure::Rejected.as_str(), "rejected");
        assert_eq!(InsertFailure::RejectedSecure.as_str(), "rejected_secure");
        assert_eq!(InsertFailure::RejectedSecure.as_history_str(), "rejected");
        assert_eq!(history_failure(false, true), InsertFailure::NoAccess);
        assert_eq!(history_failure(true, true), InsertFailure::Rejected);
        assert_eq!(history_failure(true, false), InsertFailure::NoField);
    }
}
