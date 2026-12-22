//! UI Automation policy, with no COM calls so it compiles and tests anywhere.
//!
//! [`UiaElement`] presents a [`UiaNode`] as the [`TextElement`] that
//! [`crate::target::TextTarget`] already drives, so capture retry, secure
//! refusal, focus and caret checks, settle and the whole-value fallback are the
//! same code as on macOS.
//!
//! UIA has no call that inserts at the caret: `TextPattern` only reads and
//! selects, and `ValuePattern::SetValue` replaces the whole value. The
//! "selected text" write is therefore synthetic Unicode keystrokes, and
//! `SetValue` is the whole-value fallback.

use crate::element::{
    TextElement, AX_ROLE, AX_SECURE_TEXT_FIELD, AX_SELECTED_TEXT, AX_SELECTED_TEXT_RANGE,
    AX_TEXT_AREA, AX_TEXT_FIELD, AX_VALUE,
};
use crate::logic::{contains_control, TextRange};

/// UIA control type, reduced to what the policy distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ControlKind {
    Edit,
    Document,
    Other,
}

/// Properties of an element, read live.
#[derive(Debug, Clone)]
pub(crate) struct Facts {
    /// `IsPassword`. `None` when the query failed.
    pub password: Option<bool>,
    pub kind: ControlKind,
    pub class_name: String,
    /// `FrameworkId`, for example `Win32`, `WPF`, `Chrome`, `Gecko`.
    pub framework: String,
    pub enabled: bool,
    /// `ValuePattern.IsReadOnly`. `None` without a `ValuePattern`.
    pub value_read_only: Option<bool>,
    /// The `IsReadOnly` text attribute. `None` without a `TextPattern`, or when
    /// the provider does not say.
    pub text_read_only: Option<bool>,
}

/// What `SendInput` accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sent {
    All,
    Partial,
    Nothing,
}

/// The raw calls on one element. Windows implements this with COM.
pub(crate) trait UiaNode: Clone {
    fn process_id(&self) -> Option<i32>;
    fn facts(&self) -> Facts;
    /// `ValuePattern.Value`.
    fn value(&self) -> Option<String>;
    /// Text of the `TextPattern` document range.
    fn text(&self) -> Option<String>;
    /// The single selection, as UTF-16 offsets into [`Self::text`].
    fn selection(&self) -> Option<TextRange>;
    fn set_value(&self, value: &str) -> bool;
    /// Best effort. The caller reads the selection back.
    fn select(&self, range: TextRange) -> bool;
    fn type_units(&self, units: &[u16]) -> Sent;
    fn is_same(&self, other: &Self) -> bool;
}

/// Fails closed: an element whose `IsPassword` cannot be read is secure.
fn is_secure_field(facts: &Facts) -> bool {
    facts.password != Some(false)
}

fn is_terminal_class(class_name: &str) -> bool {
    class_name.split_whitespace().any(|class| {
        matches!(
            class,
            // Windows Terminal, the console host window, xterm.js in Chromium.
            "TermControl" | "ConsoleWindowClass" | "xterm-helper-textarea"
        )
    })
}

/// True when keystrokes into this element will edit text. A read-only web page
/// is a focusable `Document` too, and typing into it fires page shortcuts, so
/// something has to say the element is writable.
fn is_editable(facts: &Facts) -> bool {
    if is_secure_field(facts) || !facts.enabled {
        return false;
    }
    if is_terminal_class(&facts.class_name) {
        return true;
    }
    if facts.value_read_only == Some(true) || facts.text_read_only == Some(true) {
        return false;
    }
    match facts.kind {
        ControlKind::Edit | ControlKind::Document => {
            facts.value_read_only == Some(false) || facts.text_read_only == Some(false)
        }
        ControlKind::Other => facts.text_read_only == Some(false),
    }
}

/// A field whose whole value may be replaced. Web frameworks are left out:
/// their `Edit` controls can be rich editors, and `SetValue` would flatten them.
fn is_plain_field(facts: &Facts, value: Option<&str>) -> bool {
    facts.kind == ControlKind::Edit
        && facts.value_read_only == Some(false)
        && !is_terminal_class(&facts.class_name)
        && !matches!(facts.framework.as_str(), "Chrome" | "Gecko")
        && value.is_some_and(|value| !value.contains(['\r', '\n']))
}

/// UTF-16 units to type, or `None` for text that could act as Return or Tab.
fn key_units(text: &str) -> Option<Vec<u16>> {
    // U+2028 and U+2029 are not control characters but editors break lines on them.
    if text.is_empty() || contains_control(text) || text.contains(['\u{2028}', '\u{2029}']) {
        return None;
    }
    Some(text.encode_utf16().collect())
}

#[derive(Clone)]
pub(crate) struct UiaElement<N: UiaNode>(pub N);

impl<N: UiaNode> UiaElement<N> {
    /// `SetValue` is offered only when the value and the text the caret offsets
    /// refer to are the same string.
    fn value_is_replaceable(&self, facts: &Facts) -> bool {
        if !is_editable(facts) {
            return false;
        }
        let value = self.0.value();
        is_plain_field(facts, value.as_deref()) && self.0.text().is_none_or(|t| Some(t) == value)
    }
}

impl<N: UiaNode> TextElement for UiaElement<N> {
    fn process_id(&self) -> Option<i32> {
        self.0.process_id()
    }

    fn is_terminal_input(&self) -> bool {
        is_terminal_class(&self.0.facts().class_name)
    }

    fn string(&self, attribute: &str) -> Option<String> {
        let facts = self.0.facts();
        match attribute {
            AX_ROLE => Some(
                if is_secure_field(&facts) {
                    AX_SECURE_TEXT_FIELD
                } else if is_plain_field(&facts, self.0.value().as_deref()) {
                    AX_TEXT_FIELD
                } else {
                    AX_TEXT_AREA
                }
                .to_string(),
            ),
            // Prefer the TextPattern text so it matches the caret offsets.
            AX_VALUE if !is_secure_field(&facts) => self.0.text().or_else(|| self.0.value()),
            _ => None,
        }
    }

    fn range(&self, attribute: &str) -> Option<TextRange> {
        if attribute != AX_SELECTED_TEXT_RANGE || is_secure_field(&self.0.facts()) {
            return None;
        }
        self.0.selection()
    }

    fn is_settable(&self, attribute: &str) -> bool {
        let facts = self.0.facts();
        match attribute {
            AX_SELECTED_TEXT => is_editable(&facts),
            AX_VALUE => self.value_is_replaceable(&facts),
            _ => false,
        }
    }

    fn set_string(&self, attribute: &str, string: &str) -> bool {
        if !self.is_settable(attribute) {
            return false;
        }
        match attribute {
            AX_SELECTED_TEXT => {
                let Some(units) = key_units(string) else {
                    return false;
                };
                match self.0.type_units(&units) {
                    Sent::All => true,
                    // Reporting success stops a second write; verification then
                    // fails. A terminal is not verified, so it must report failure.
                    Sent::Partial => !self.is_terminal_input(),
                    Sent::Nothing => false,
                }
            }
            AX_VALUE => self.0.set_value(string),
            _ => false,
        }
    }

    fn set_range(&self, attribute: &str, range: TextRange) -> bool {
        attribute == AX_SELECTED_TEXT_RANGE && self.0.select(range)
    }

    fn is_same_element(&self, other: &Self) -> bool {
        self.0.is_same(&other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::NullClock;
    use crate::logic::{replacing, utf16_len};
    use crate::outcome::{InsertFailure, InsertOutcome};
    use crate::target::TextTarget;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::time::Duration;

    struct State {
        facts: Facts,
        value: String,
        caret: TextRange,
        has_text_pattern: bool,
        keys: Sent,
        typed: String,
        set_values: Vec<String>,
        content_reads: u32,
    }

    #[derive(Clone)]
    struct FakeNode(Rc<RefCell<State>>);

    fn facts(kind: ControlKind, framework: &str) -> Facts {
        Facts {
            password: Some(false),
            kind,
            class_name: String::new(),
            framework: framework.into(),
            enabled: true,
            value_read_only: Some(false),
            text_read_only: Some(false),
        }
    }

    fn node(value: &str, facts: Facts) -> FakeNode {
        FakeNode(Rc::new(RefCell::new(State {
            facts,
            value: value.into(),
            caret: TextRange::caret(utf16_len(value) as i64),
            has_text_pattern: true,
            keys: Sent::All,
            typed: String::new(),
            set_values: Vec::new(),
            content_reads: 0,
        })))
    }

    impl UiaNode for FakeNode {
        fn process_id(&self) -> Option<i32> {
            Some(7)
        }
        fn facts(&self) -> Facts {
            self.0.borrow().facts.clone()
        }
        fn value(&self) -> Option<String> {
            let mut s = self.0.borrow_mut();
            s.content_reads += 1;
            s.facts.value_read_only.map(|_| s.value.clone())
        }
        fn text(&self) -> Option<String> {
            let mut s = self.0.borrow_mut();
            s.content_reads += 1;
            s.has_text_pattern.then(|| s.value.clone())
        }
        fn selection(&self) -> Option<TextRange> {
            let s = self.0.borrow();
            s.has_text_pattern.then_some(s.caret)
        }
        fn set_value(&self, value: &str) -> bool {
            let mut s = self.0.borrow_mut();
            s.value = value.into();
            s.caret = TextRange::caret(0);
            s.set_values.push(value.into());
            true
        }
        fn select(&self, range: TextRange) -> bool {
            self.0.borrow_mut().caret = range;
            true
        }
        fn type_units(&self, units: &[u16]) -> Sent {
            let mut s = self.0.borrow_mut();
            if s.keys == Sent::Nothing {
                return Sent::Nothing;
            }
            let units = match s.keys {
                Sent::Partial => &units[..1],
                _ => units,
            };
            let text = String::from_utf16(units).unwrap();
            s.typed.push_str(&text);
            let (value, caret) = replacing(s.caret, &s.value, &text).unwrap();
            s.value = value;
            s.caret = TextRange::caret(caret);
            s.keys
        }
        fn is_same(&self, other: &Self) -> bool {
            Rc::ptr_eq(&self.0, &other.0)
        }
    }

    fn capture(node: &FakeNode) -> Result<TextTarget<UiaElement<FakeNode>>, InsertFailure> {
        let element = UiaElement(node.clone());
        TextTarget::capture(
            true,
            move || Some(element.clone()),
            || false,
            NullClock,
            vec![Duration::from_millis(1)],
        )
    }

    #[test]
    fn password_or_unknown_password_is_refused_without_reading_content() {
        for password in [Some(true), None] {
            let mut f = facts(ControlKind::Edit, "Win32");
            f.password = password;
            let field = node("hunter2", f);
            assert_eq!(capture(&field).err(), Some(InsertFailure::RejectedSecure));
            assert_eq!(field.0.borrow().content_reads, 0);
        }
    }

    #[test]
    fn a_field_that_turns_into_a_password_field_gets_nothing_more() {
        let field = node("", facts(ControlKind::Edit, "Chrome"));
        let mut target = capture(&field).ok().unwrap();
        field.0.borrow_mut().facts.password = Some(true);
        assert_eq!(
            target.insert("secret"),
            InsertOutcome::Pending(InsertFailure::RejectedSecure)
        );
        assert!(field.0.borrow().typed.is_empty());
    }

    #[test]
    fn chunks_are_typed_and_verified() {
        for framework in ["Win32", "Chrome"] {
            let field = node("", facts(ControlKind::Edit, framework));
            let mut target = capture(&field).ok().unwrap();
            assert!(target.insert("Hola").inserted());
            assert!(target.insert("mundo 👋").inserted());
            assert_eq!(field.0.borrow().value, "Hola mundo 👋");
            assert!(field.0.borrow().set_values.is_empty());
        }
    }

    #[test]
    fn only_writable_elements_are_captured() {
        let mut page = facts(ControlKind::Document, "Chrome");
        page.value_read_only = Some(true);
        page.text_read_only = Some(true);
        let mut silent = facts(ControlKind::Document, "Chrome");
        silent.value_read_only = None;
        silent.text_read_only = None;
        let mut button = facts(ControlKind::Other, "Win32");
        button.text_read_only = None;
        let mut disabled = facts(ControlKind::Edit, "Win32");
        disabled.enabled = false;
        for f in [page, silent, button, disabled] {
            assert_eq!(capture(&node("", f)).err(), Some(InsertFailure::NoField));
        }

        let mut editor = facts(ControlKind::Document, "Win32");
        editor.value_read_only = None;
        assert!(capture(&node("", editor)).is_ok());
    }

    #[test]
    fn blocked_keystrokes_fall_back_to_set_value_on_plain_fields_only() {
        let plain = node("ab", facts(ControlKind::Edit, "Win32"));
        plain.0.borrow_mut().keys = Sent::Nothing;
        let mut target = capture(&plain).ok().unwrap();
        assert!(target.insert("cd").inserted());
        assert!(target.insert("ef").inserted());
        assert_eq!(plain.0.borrow().value, "ab cd ef");
        assert_eq!(plain.0.borrow().set_values.len(), 2);

        for (value, f) in [
            ("ab", facts(ControlKind::Edit, "Chrome")),
            ("ab", facts(ControlKind::Edit, "Gecko")),
            ("ab", facts(ControlKind::Document, "Win32")),
            ("a\r\nb", facts(ControlKind::Edit, "Win32")),
        ] {
            let field = node(value, f);
            field.0.borrow_mut().keys = Sent::Nothing;
            assert!(!capture(&field).ok().unwrap().insert("cd").inserted());
            assert!(field.0.borrow().set_values.is_empty());
        }
    }

    #[test]
    fn partial_send_is_never_followed_by_a_second_write() {
        let field = node("", facts(ControlKind::Edit, "Win32"));
        field.0.borrow_mut().keys = Sent::Partial;
        let mut target = capture(&field).ok().unwrap();
        // The value changed, so the settle tail accepts it and stops the target.
        let _ = target.insert("Hola");
        assert!(!target.insert("mundo").inserted());
        assert!(field.0.borrow().set_values.is_empty());
    }

    #[test]
    fn terminals_are_typed_into_but_never_replaced() {
        for class in ["TermControl", "xterm-helper-textarea focused"] {
            let mut f = facts(ControlKind::Other, "XAML");
            f.class_name = class.into();
            f.value_read_only = None;
            f.text_read_only = None;
            let term = node("", f);
            let mut target = capture(&term).ok().unwrap();
            assert!(target.insert("ls").inserted());
            assert_eq!(term.0.borrow().typed, "ls");
            term.0.borrow_mut().keys = Sent::Partial;
            assert!(!target.insert("pwd").inserted());
            assert!(term.0.borrow().set_values.is_empty());
        }
    }

    #[test]
    fn nothing_that_acts_as_return_is_typed() {
        for text in ["a\n", "a\r", "a\t", "a\u{2028}b", "a\u{2029}", ""] {
            assert_eq!(key_units(text), None, "{text:?}");
        }
        let field = node("", facts(ControlKind::Edit, "Win32"));
        let element = UiaElement(field.clone());
        assert!(!element.set_string(AX_SELECTED_TEXT, "a\u{2028}b"));
        assert!(field.0.borrow().typed.is_empty());
    }

    #[test]
    fn value_that_differs_from_the_text_is_not_replaced() {
        #[derive(Clone)]
        struct Differs(FakeNode);
        impl UiaNode for Differs {
            fn process_id(&self) -> Option<i32> {
                self.0.process_id()
            }
            fn facts(&self) -> Facts {
                self.0.facts()
            }
            fn value(&self) -> Option<String> {
                Some("masked".into())
            }
            fn text(&self) -> Option<String> {
                self.0.text()
            }
            fn selection(&self) -> Option<TextRange> {
                self.0.selection()
            }
            fn set_value(&self, value: &str) -> bool {
                self.0.set_value(value)
            }
            fn select(&self, range: TextRange) -> bool {
                self.0.select(range)
            }
            fn type_units(&self, units: &[u16]) -> Sent {
                self.0.type_units(units)
            }
            fn is_same(&self, other: &Self) -> bool {
                self.0.is_same(&other.0)
            }
        }
        let element = UiaElement(Differs(node("ab", facts(ControlKind::Edit, "Win32"))));
        assert!(!element.is_settable(AX_VALUE));
    }
}
