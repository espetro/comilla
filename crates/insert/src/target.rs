//! Captured focused field. Port of Swift `TextTarget`.
//!
//! `insert` writes only into that same field and can run once for each chunk
//! of a dictation. In a document, check the caret after every write. A
//! terminal owns its cursor and receives text through a hidden input. Always
//! check focus and secure input. Never write to the clipboard.

use std::time::Duration;

use crate::clock::{default_settle_delays, Clock, CAPTURE_RETRY};
use crate::element::{
    selection_range, TextElement, AX_ROLE, AX_SELECTED_TEXT, AX_SELECTED_TEXT_RANGE, AX_SUBROLE,
    AX_VALUE,
};
use crate::logic::{
    can_replace_value, confirm_poll, confirm_timeout, contains_control, is_secure, replacing,
    spaced, ConfirmPoll, TextRange,
};
use crate::outcome::{InsertFailure, InsertOutcome};

/// The text field that had keyboard focus when dictation started.
pub struct TextTarget<E: TextElement> {
    element: E,
    terminal: bool,
    current_focus: Box<dyn Fn() -> Option<E>>,
    secure_input_enabled: Box<dyn Fn() -> bool>,
    clock: Box<dyn Clock>,
    settle_delays: Vec<Duration>,
    expected_selection: Option<TextRange>,
    last_typed: Option<char>,
    is_stopped: bool,
}

impl<E: TextElement + 'static> TextTarget<E> {
    pub fn new(
        element: E,
        current_focus: impl Fn() -> Option<E> + 'static,
        secure_input_enabled: impl Fn() -> bool + 'static,
        clock: impl Clock + 'static,
        settle_delays: Vec<Duration>,
    ) -> Self {
        let terminal = element.is_terminal_input();
        let expected_selection = if terminal {
            None
        } else {
            selection_range(&element)
        };
        Self {
            element,
            terminal,
            current_focus: Box::new(current_focus),
            secure_input_enabled: Box::new(secure_input_enabled),
            clock: Box::new(clock),
            settle_delays,
            expected_selection,
            last_typed: None,
            is_stopped: false,
        }
    }

    /// Captures the focused editable text element.
    pub fn capture(
        trusted: bool,
        focus: impl Fn() -> Option<E> + 'static,
        secure_input_enabled: impl Fn() -> bool + Clone + 'static,
        clock: impl Clock + 'static,
        settle_delays: Vec<Duration>,
    ) -> Result<Self, InsertFailure> {
        if !trusted {
            return Err(InsertFailure::NoAccess);
        }
        let focus = std::rc::Rc::new(focus);
        let mut element = focus();
        if element.is_none() {
            clock.sleep(CAPTURE_RETRY);
            if clock.is_cancelled() {
                return Err(InsertFailure::NoField);
            }
            element = focus();
        }
        let element = match element {
            Some(element) => element,
            None => return Err(InsertFailure::NoField),
        };
        if (secure_input_enabled)() || element_is_secure(&element) {
            return Err(InsertFailure::RejectedSecure);
        }
        let current_focus = {
            let focus = focus.clone();
            move || focus()
        };
        let target = Self::new(
            element,
            current_focus,
            secure_input_enabled,
            clock,
            settle_delays,
        );
        if !target.is_usable(&target.element) {
            return Err(InsertFailure::NoField);
        }
        Ok(target)
    }

    pub fn capture_default(
        trusted: bool,
        focus: impl Fn() -> Option<E> + 'static,
        secure_input_enabled: impl Fn() -> bool + Clone + 'static,
        clock: impl Clock + 'static,
    ) -> Result<Self, InsertFailure> {
        Self::capture(
            trusted,
            focus,
            secure_input_enabled,
            clock,
            default_settle_delays(),
        )
    }

    /// Inserts `text` at the selection. Replaces the selected text, if any.
    /// At a caret it adds the spaces that separate words.
    pub fn insert(&mut self, transcript: &str) -> InsertOutcome {
        if self.is_stopped || transcript.is_empty() || contains_control(transcript) {
            return InsertOutcome::Pending(InsertFailure::Rejected);
        }
        if (self.secure_input_enabled)() || element_is_secure(&self.element) {
            return InsertOutcome::Pending(InsertFailure::RejectedSecure);
        }
        if !self.still_focused() {
            return InsertOutcome::Pending(InsertFailure::Rejected);
        }
        if self.write(transcript) {
            InsertOutcome::Inserted
        } else {
            InsertOutcome::Pending(InsertFailure::Rejected)
        }
    }

    fn write(&mut self, transcript: &str) -> bool {
        let before = if self.terminal {
            None
        } else {
            self.element.string(AX_VALUE)
        };
        let text = spaced(
            transcript,
            before.as_deref(),
            self.expected_selection,
            self.last_typed,
        );
        // Do not fall back after a reported success: a late update could insert the text twice.
        if self.element.is_settable(AX_SELECTED_TEXT)
            && self.element.set_string(AX_SELECTED_TEXT, &text)
        {
            if self.terminal {
                self.last_typed = text.chars().last();
                return true;
            }
            return self.confirm(&text, self.expected_selection, before.as_deref());
        }
        let Some(before) = before else {
            return false;
        };
        if !self.still_focused()
            || self.element.string(AX_VALUE).as_deref() != Some(before.as_str())
        {
            return false;
        }
        self.replace_value(&before, &text)
    }

    fn still_focused(&self) -> bool {
        if self.clock.is_cancelled() {
            return false;
        }
        let Some(focused) = (self.current_focus)() else {
            return false;
        };
        if !focused.is_same_element(&self.element) || !self.is_usable(&self.element) {
            return false;
        }
        self.terminal || selection_range(&self.element) == self.expected_selection
    }

    pub fn is_usable(&self, candidate: &E) -> bool {
        if (self.secure_input_enabled)() || element_is_secure(candidate) {
            return false;
        }
        candidate.is_settable(AX_SELECTED_TEXT) || (!self.terminal && can_replace_of(candidate))
    }

    fn confirm(&mut self, text: &str, selection: Option<TextRange>, before: Option<&str>) -> bool {
        self.is_stopped = true;
        let delays = std::iter::once(Duration::ZERO).chain(self.settle_delays.iter().copied());
        for delay in delays {
            if delay > Duration::ZERO {
                self.clock.sleep(delay);
                if self.clock.is_cancelled() {
                    return false;
                }
            }
            let value = self.element.string(AX_VALUE);
            match confirm_poll(
                value.as_deref(),
                selection_range(&self.element),
                text,
                selection,
                before,
            ) {
                ConfirmPoll::Confirmed { caret } => {
                    self.expected_selection = Some(caret);
                    self.last_typed = text.chars().last();
                    self.is_stopped = false;
                    return true;
                }
                ConfirmPoll::KeepWaiting => {}
            }
        }
        if before.is_none() {
            return true;
        }
        confirm_timeout(before, self.element.string(AX_VALUE).as_deref())
    }

    fn replace_value(&mut self, value: &str, text: &str) -> bool {
        if !can_replace_of(&self.element) {
            return false;
        }
        let Some(selection) = self.expected_selection else {
            return false;
        };
        let Some((edit, caret_loc)) = replacing(selection, value, text) else {
            return false;
        };
        if !self.element.set_string(AX_VALUE, &edit) {
            return false;
        }
        let caret = TextRange::caret(caret_loc);
        let _ = self.element.set_range(AX_SELECTED_TEXT_RANGE, caret);
        if self.element.string(AX_VALUE).as_deref() != Some(edit.as_str()) {
            self.is_stopped = true;
            return false;
        }
        if selection_range(&self.element) == Some(caret) {
            self.expected_selection = Some(caret);
            self.last_typed = text.chars().last();
        } else {
            self.is_stopped = true;
        }
        true
    }

    pub fn is_stopped(&self) -> bool {
        self.is_stopped
    }
}

fn element_is_secure<E: TextElement>(element: &E) -> bool {
    is_secure(
        element.string(AX_ROLE).as_deref(),
        element.string(AX_SUBROLE).as_deref(),
    )
}

fn can_replace_of<E: TextElement>(field: &E) -> bool {
    can_replace_value(
        field.string(AX_ROLE).as_deref(),
        field.is_settable(AX_VALUE),
        field.is_terminal_input(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::NullClock;
    use crate::test_support::FakeElement;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    fn make_target(element: FakeElement) -> TextTarget<FakeElement> {
        make_target_focus(element.clone(), move || Some(element.clone()), || false)
    }

    fn make_target_focus(
        element: FakeElement,
        focus: impl Fn() -> Option<FakeElement> + 'static,
        secure: impl Fn() -> bool + 'static,
    ) -> TextTarget<FakeElement> {
        TextTarget::new(
            element,
            focus,
            secure,
            NullClock,
            vec![Duration::from_millis(1)],
        )
    }

    fn inserted(target: &mut TextTarget<FakeElement>, text: &str) -> bool {
        target.insert(text).inserted()
    }

    #[test]
    fn terminal_keeps_receiving_words_when_its_hidden_caret_resets() {
        let field = FakeElement::new("unrelated input");
        field.set_terminal(true);
        let mut target = make_target(field.clone());
        assert!(inserted(&mut target, "So this is"));
        assert!(inserted(&mut target, "part"));
        assert!(inserted(&mut target, "of the"));
        assert!(inserted(&mut target, "test"));
        assert_eq!(field.terminal_text(), "So this is part of the test");
        assert_eq!(field.value(), Some("unrelated input".into()));
    }

    #[test]
    fn terminal_checks_focus_and_security_before_every_write() {
        let field = FakeElement::default();
        field.set_terminal(true);
        let focus = Rc::new(RefCell::new(Some(field.clone())));
        let secured = Rc::new(Cell::new(false));
        let mut target = make_target_focus(
            field.clone(),
            {
                let focus = focus.clone();
                move || focus.borrow().clone()
            },
            {
                let secured = secured.clone();
                move || secured.get()
            },
        );
        assert!(inserted(&mut target, "Hola"));
        secured.set(true);
        assert!(!inserted(&mut target, "secreto"));
        secured.set(false);
        assert!(!inserted(&mut target, "send\n"));
        field.set_subrole(Some(crate::element::AX_SECURE_TEXT_FIELD));
        assert!(!inserted(&mut target, "secret"));
        field.set_subrole(None);
        let other = FakeElement::default();
        *focus.borrow_mut() = Some(other.clone());
        assert!(!inserted(&mut target, "other field"));
        assert_eq!(field.terminal_text(), "Hola");
        assert!(other.writes().is_empty());
    }

    #[test]
    fn a_terminal_never_replaces_the_entire_value() {
        let field = FakeElement::new("buffer");
        field.set_terminal(true);
        field.set_rejects_selected_text(true);
        assert!(!inserted(&mut make_target(field.clone()), "secret"));
        field.set_settable_selected_text(false);
        assert!(!inserted(&mut make_target(field.clone()), "secret"));
        assert_eq!(field.value(), Some("buffer".into()));
        assert_eq!(field.writes(), vec![AX_SELECTED_TEXT]);
    }

    #[test]
    fn captures_web_field_that_appears_after_first_request() {
        for secure in [false, true] {
            let field = FakeElement::default();
            let requests = Rc::new(Cell::new(0));
            let target = TextTarget::capture(
                true,
                {
                    let field = field.clone();
                    let requests = requests.clone();
                    move || {
                        let n = requests.get() + 1;
                        requests.set(n);
                        if n == 1 {
                            None
                        } else {
                            Some(field.clone())
                        }
                    }
                },
                move || secure,
                NullClock,
                vec![Duration::from_millis(1)],
            );
            assert_eq!(requests.get(), 2);
            if secure {
                assert_eq!(target.err(), Some(InsertFailure::RejectedSecure));
                assert!(field.writes().is_empty());
            } else {
                let mut target = target.expect("usable field");
                assert!(inserted(&mut target, "Ready"));
                assert_eq!(field.value(), Some("Ready".into()));
            }
        }
    }

    #[test]
    fn prefers_selected_text_and_replaces_selection() {
        let field = FakeElement::with_selection(
            "Hello there",
            TextRange {
                location: 6,
                length: 5,
            },
        );
        assert!(inserted(&mut make_target(field.clone()), "world"));
        assert_eq!(field.value(), Some("Hello world".into()));
        assert_eq!(field.writes(), vec![AX_SELECTED_TEXT]);
    }

    #[test]
    fn consecutive_phrases_have_one_space() {
        for selected_text in [true, false] {
            let field = FakeElement::default();
            if !selected_text {
                field.set_settable_selected_text(false);
            }
            let mut target = make_target(field.clone());
            assert!(inserted(&mut target, "Come in."));
            assert!(inserted(&mut target, "¿Qué tal?"));
            assert_eq!(field.value(), Some("Come in. ¿Qué tal?".into()));
            let spaced = FakeElement::new("Hola ");
            if !selected_text {
                spaced.set_settable_selected_text(false);
            }
            assert!(inserted(&mut make_target(spaced.clone()), "mundo"));
            assert_eq!(spaced.value(), Some("Hola mundo".into()));
        }
    }

    fn for_both_methods(value: &str, caret: Option<i64>, body: impl Fn(FakeElement)) {
        for selected_text in [true, false] {
            let field = match caret {
                Some(c) => FakeElement::with_selection(value, TextRange::caret(c)),
                None => FakeElement::new(value),
            };
            if !selected_text {
                field.set_settable_selected_text(false);
            }
            body(field);
        }
    }

    #[test]
    fn one_target_inserts_consecutive_chunks() {
        for_both_methods("", None, |field| {
            let mut target = make_target(field.clone());
            for chunk in ["Hola", "mundo", ",", "¿qué tal?", "Fine"] {
                assert!(inserted(&mut target, chunk), "{chunk}");
            }
            assert_eq!(field.value(), Some("Hola mundo, ¿qué tal? Fine".into()));
        });
    }

    #[test]
    fn chunks_in_the_middle_of_a_field_keep_words_apart() {
        for caret in [5, 6] {
            for_both_methods("Hello world", Some(caret), |field| {
                let mut target = make_target(field.clone());
                assert!(inserted(&mut target, "big"));
                assert!(inserted(&mut target, "blue"));
                assert_eq!(field.value(), Some("Hello big blue world".into()));
                assert!(inserted(&mut target, "👋"));
                assert_eq!(field.value(), Some("Hello big blue 👋 world".into()));
            });
        }
    }

    #[test]
    fn chunks_after_replaced_selection_are_spaced() {
        let field = FakeElement::with_selection(
            "Hello there",
            TextRange {
                location: 6,
                length: 5,
            },
        );
        let mut target = make_target(field.clone());
        assert!(inserted(&mut target, "world"));
        assert!(inserted(&mut target, "again"));
        assert_eq!(field.value(), Some("Hello world again".into()));
    }

    #[test]
    fn waits_for_editor_that_applies_writes_later() {
        let field = FakeElement::default();
        field.set_selected_text_delay(1);
        let mut target = make_target(field.clone());
        assert!(inserted(&mut target, "Hola"));
        field.set_selected_text_delay(2);
        assert!(inserted(&mut target, "mundo"));
        assert_eq!(field.value(), Some("Hola mundo".into()));
    }

    struct ApplyOnSleep(FakeElement);

    impl Clock for ApplyOnSleep {
        fn sleep(&self, duration: Duration) {
            if !duration.is_zero() {
                self.0.apply("Hola");
            }
        }
    }

    #[test]
    fn a_slow_editor_confirms_when_the_write_lands_during_settle() {
        let field = FakeElement::default();
        field.set_applies_selected_text(false);
        let mut target = TextTarget::new(
            field.clone(),
            {
                let field = field.clone();
                move || Some(field.clone())
            },
            || false,
            ApplyOnSleep(field.clone()),
            vec![Duration::from_millis(1)],
        );
        assert!(inserted(&mut target, "Hola"));
        assert_eq!(field.writes().len(), 1);
    }

    #[test]
    fn a_rejected_write_cannot_retarget_the_fallback() {
        let field = FakeElement::new("Hello");
        field.set_rejects_selected_text(true);
        let other = FakeElement::new("Other");
        let mut target = make_target_focus(
            field.clone(),
            {
                let field = field.clone();
                let other = other.clone();
                move || {
                    if field.writes().is_empty() {
                        Some(field.clone())
                    } else {
                        Some(other.clone())
                    }
                }
            },
            || false,
        );
        assert!(!inserted(&mut target, "world"));
        assert_eq!(field.value(), Some("Hello".into()));
        assert!(other.writes().is_empty());
    }

    struct CancelAfterSleep(Arc<AtomicBool>);

    impl Clock for CancelAfterSleep {
        fn sleep(&self, _duration: Duration) {
            self.0.store(true, Ordering::SeqCst);
        }
        fn is_cancelled(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
    }

    #[test]
    fn cancelling_an_unconfirmed_edit_cannot_send_another_chunk() {
        let field = FakeElement::default();
        field.set_applies_selected_text(false);
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut target = TextTarget::new(
            field.clone(),
            {
                let field = field.clone();
                move || Some(field.clone())
            },
            || false,
            CancelAfterSleep(cancelled),
            vec![Duration::from_millis(1)],
        );
        assert!(!inserted(&mut target, "one"));
        assert!(!inserted(&mut target, "two"));
        assert!(!inserted(&mut target, "three"));
        assert_eq!(field.writes().len(), 1);
        assert!(target.is_stopped());
    }

    #[test]
    fn a_field_that_exposes_only_its_caret_still_gets_spaces() {
        let field = FakeElement::default();
        field.set_conceals_value(true);
        let mut target = make_target(field.clone());
        for text in ["Hola", "otra vez", "!", "¿Qué tal?"] {
            assert!(inserted(&mut target, text), "{text}");
        }
        assert_eq!(field.hidden_value(), "Hola otra vez! ¿Qué tal?");
    }

    #[test]
    fn refuses_chunk_after_caret_or_text_moves() {
        for_both_methods("", None, |field| {
            let mut target = make_target(field.clone());
            assert!(inserted(&mut target, "Hola"));
            field.set_selection(TextRange::caret(0));
            assert!(!inserted(&mut target, "mundo"));
            field.set_selection(TextRange::caret(4));
            assert!(inserted(&mut target, "mundo"));
            field.set_value("Hola mundo!");
            field.set_selection(TextRange::caret(11));
            assert!(!inserted(&mut target, "adiós"));
            assert_eq!(field.value(), Some("Hola mundo!".into()));
        });
    }

    #[test]
    fn refuses_chunk_after_focus_or_secure_input_changes() {
        let field = FakeElement::default();
        let other = FakeElement::default();
        let focused = Rc::new(RefCell::new(Some(field.clone())));
        let secure = Rc::new(Cell::new(false));
        let mut target = make_target_focus(
            field.clone(),
            {
                let focused = focused.clone();
                move || focused.borrow().clone()
            },
            {
                let secure = secure.clone();
                move || secure.get()
            },
        );
        assert!(inserted(&mut target, "one"));
        *focused.borrow_mut() = Some(other.clone());
        assert!(!inserted(&mut target, "two"));
        *focused.borrow_mut() = Some(field.clone());
        secure.set(true);
        assert!(!inserted(&mut target, "two"));
        secure.set(false);
        assert!(inserted(&mut target, "two"));
        assert_eq!(field.value(), Some("one two".into()));
        assert!(other.writes().is_empty());
    }

    #[test]
    fn stops_after_write_that_applies_too_late() {
        let field = FakeElement::new("ab");
        field.set_applies_selected_text(false);
        let mut target = make_target(field.clone());
        assert!(!inserted(&mut target, "x"));
        field.apply(" x");
        assert!(!inserted(&mut target, "x"));
        assert!(!inserted(&mut target, "y"));
        assert_eq!(field.value(), Some("ab x".into()));
        assert_eq!(field.writes(), vec![AX_SELECTED_TEXT]);
    }

    #[test]
    fn stops_when_app_puts_text_somewhere_else() {
        let field = FakeElement::new("ab");
        field.set_moves_caret(false);
        let mut target = make_target(field.clone());
        assert!(inserted(&mut target, "x"));
        assert!(!inserted(&mut target, "y"));
        assert_eq!(field.value(), Some("ab x".into()));
        assert_eq!(field.writes(), vec![AX_SELECTED_TEXT]);
    }

    #[test]
    fn falls_back_to_value_when_selected_text_is_not_settable() {
        let field = FakeElement::with_selection(
            "a👋xb",
            TextRange {
                location: 3,
                length: 1,
            },
        );
        field.set_settable_selected_text(false);
        assert!(inserted(&mut make_target(field.clone()), "Ü"));
        assert_eq!(field.value(), Some("a👋Üb".into()));
        assert_eq!(field.selection().map(|s| s.location), Some(4));
        assert_eq!(field.writes(), vec![AX_VALUE]);
    }

    #[test]
    fn falls_back_to_value_when_selected_text_write_fails() {
        let field = FakeElement::with_selection(
            "axb",
            TextRange {
                location: 1,
                length: 1,
            },
        );
        field.set_rejects_selected_text(true);
        assert!(inserted(&mut make_target(field.clone()), "-"));
        assert_eq!(field.value(), Some("a-b".into()));
    }

    #[test]
    fn reports_failure_without_second_write_when_app_ignores_selected_text() {
        let field = FakeElement::new("ab");
        field.set_applies_selected_text(false);
        assert!(!inserted(&mut make_target(field.clone()), "x"));
        assert_eq!(field.value(), Some("ab".into()));
        assert_eq!(field.writes(), vec![AX_SELECTED_TEXT]);
    }

    #[test]
    fn rejects_secure_fields() {
        for set_role in [true, false] {
            let field = FakeElement::default();
            if set_role {
                field.set_role(crate::element::AX_SECURE_TEXT_FIELD);
            } else {
                field.set_subrole(Some(crate::element::AX_SECURE_TEXT_FIELD));
            }
            assert!(!inserted(&mut make_target(field.clone()), "secret"));
            assert!(field.writes().is_empty());
        }
    }

    #[test]
    fn rejects_when_secure_input_is_on() {
        let field = FakeElement::default();
        let mut target = make_target_focus(
            field.clone(),
            {
                let field = field.clone();
                move || Some(field.clone())
            },
            || true,
        );
        assert!(!inserted(&mut target, "x"));
        assert!(field.writes().is_empty());
        assert_eq!(
            target.insert("x"),
            InsertOutcome::Pending(InsertFailure::RejectedSecure)
        );
    }

    #[test]
    fn rejects_moved_cursor_for_both_insertion_methods() {
        for selected_text in [true, false] {
            let field = FakeElement::new("abcd");
            if !selected_text {
                field.set_settable_selected_text(false);
            }
            let mut target = make_target(field.clone());
            field.set_selection(TextRange {
                location: 0,
                length: 1,
            });
            assert!(!inserted(&mut target, "x"));
            assert!(field.writes().is_empty());
        }
    }

    #[test]
    fn does_not_overwrite_rich_text_when_selection_is_read_only() {
        let field = FakeElement::new("title");
        field.set_role(crate::element::AX_TEXT_AREA);
        field.set_settable_selected_text(false);
        assert!(!inserted(&mut make_target(field.clone()), "x"));
        assert!(field.writes().is_empty());
    }

    #[test]
    fn rejects_changed_or_missing_focus() {
        let field = FakeElement::default();
        let other = FakeElement::default();
        let mut moved = make_target_focus(
            field.clone(),
            {
                let other = other.clone();
                move || Some(other.clone())
            },
            || false,
        );
        assert!(!inserted(&mut moved, "x"));
        let mut missing = make_target_focus(field.clone(), || None, || false);
        assert!(!inserted(&mut missing, "x"));
        assert!(field.writes().is_empty() && other.writes().is_empty());
    }

    #[test]
    fn rejects_read_only_elements_and_empty_text() {
        let read_only = FakeElement::new("label");
        read_only.clear_settable();
        let target = make_target(read_only.clone());
        assert!(!target.is_usable(&read_only));
        let mut target = make_target(read_only.clone());
        assert!(!inserted(&mut target, "x"));

        let field = FakeElement::default();
        assert!(!inserted(&mut make_target(field.clone()), ""));
        assert!(field.writes().is_empty());
    }

    #[test]
    fn rejects_control_characters_for_both_insertion_methods() {
        for selected_text in [true, false] {
            let field = FakeElement::default();
            if !selected_text {
                field.set_settable_selected_text(false);
            }
            let mut target = make_target(field.clone());
            for text in ["send\r", "send\n", "tab\t", "escape\u{1B}"] {
                assert!(!inserted(&mut target, text));
            }
            assert!(field.writes().is_empty());
        }
    }

    #[test]
    fn capture_without_trust_is_no_access() {
        let field = FakeElement::default();
        let result = TextTarget::capture(
            false,
            {
                let field = field.clone();
                move || Some(field.clone())
            },
            || false,
            NullClock,
            vec![],
        );
        assert!(matches!(result, Err(InsertFailure::NoAccess)));
    }

    #[test]
    fn capture_without_field_is_no_field() {
        let result = TextTarget::<FakeElement>::capture(true, || None, || false, NullClock, vec![]);
        assert!(matches!(result, Err(InsertFailure::NoField)));
    }
}
