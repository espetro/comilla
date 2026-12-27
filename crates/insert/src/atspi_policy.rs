//! AT-SPI policy, with no D-Bus calls so it compiles and tests anywhere.
//!
//! [`AtSpiElement`] presents an [`AtSpiNode`] as the [`TextElement`] that
//! [`crate::target::TextTarget`] already drives, so capture retry, secure
//! refusal, focus and caret checks, settle and the whole-value fallback are the
//! same code as on macOS and Windows.
//!
//! The "selected text" write is `EditableText.InsertText`. Elements without
//! that interface, such as terminals and Chromium fields, get synthetic key
//! events, which only work on an X11 session. `SetTextContents` is the
//! whole-value fallback. AT-SPI's `Value` interface is numeric, so it has no
//! use here.
//!
//! AT-SPI offsets count characters. [`crate::target::TextTarget`] counts UTF-16
//! units, so every offset is converted here.

use crate::element::{
    TextElement, AX_ROLE, AX_SECURE_TEXT_FIELD, AX_SELECTED_TEXT, AX_SELECTED_TEXT_RANGE,
    AX_TEXT_AREA, AX_TEXT_FIELD, AX_VALUE,
};
use crate::logic::{contains_control, utf16_len, utf16_to_byte, TextRange};

/// AT-SPI role, reduced to what the policy distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Password,
    Terminal,
    Entry,
    Text,
    Other,
}

/// Properties of an element, read live.
#[derive(Debug, Clone)]
pub(crate) struct Facts {
    /// `None` when the role query failed.
    pub kind: Option<Kind>,
    /// The `Editable` state.
    pub editable: bool,
    pub read_only: bool,
    pub enabled: bool,
    pub single_line: bool,
    pub multi_line: bool,
    /// Has the `EditableText` interface.
    pub editable_text: bool,
    /// A browser or Electron app, or an app whose toolkit cannot be read.
    pub web: bool,
    /// The element is xterm.js in a web view.
    pub xterm: bool,
    /// Key events can be synthesized in this session.
    pub can_type: bool,
}

/// How a write went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wrote {
    Yes,
    No,
    /// No reply. The text may or may not be there.
    Unknown,
}

/// Whether synthetic key events reach the focused field. The registry types
/// through X11, so on Wayland it would report success and reach nothing, or
/// only XWayland windows.
pub(crate) fn can_synthesize_keys(
    session_type: Option<&str>,
    wayland_display: Option<&str>,
    display: Option<&str>,
) -> bool {
    let set = |value: Option<&str>| value.is_some_and(|value| !value.is_empty());
    !set(wayland_display) && session_type != Some("wayland") && set(display)
}

/// The raw calls on one element. Linux implements this over D-Bus. Offsets are
/// in characters.
pub(crate) trait AtSpiNode: Clone {
    fn process_id(&self) -> Option<i32>;
    fn facts(&self) -> Facts;
    /// The whole content of the `Text` interface.
    fn text(&self) -> Option<String>;
    fn caret(&self) -> Option<i32>;
    /// `Text` selections as start and end pairs.
    fn selections(&self) -> Option<Vec<(i32, i32)>>;
    fn set_caret(&self, offset: i32) -> bool;
    fn insert_text(&self, offset: i32, text: &str) -> Wrote;
    fn delete_text(&self, start: i32, end: i32) -> bool;
    fn set_contents(&self, text: &str) -> bool;
    fn type_string(&self, text: &str) -> Wrote;
    fn is_same(&self, other: &Self) -> bool;
}

fn is_terminal(facts: &Facts) -> bool {
    facts.kind == Some(Kind::Terminal) || facts.xterm
}

/// Text made of one mask character. GTK reports a hidden entry's bullets as its
/// text, and GTK4 does not give every hidden entry the password role.
fn looks_masked(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(first @ ('•' | '●' | '*')) => chars.all(|c| c == first),
        _ => false,
    }
}

/// Fails closed: an element whose role cannot be read is secure. A password
/// role is refused before its text is read.
fn is_secure_field<N: AtSpiNode>(node: &N, facts: &Facts) -> bool {
    match facts.kind {
        None | Some(Kind::Password) => true,
        // A terminal line such as `***` is ordinary output.
        _ if is_terminal(facts) => false,
        _ => node.text().is_some_and(|text| looks_masked(&text)),
    }
}

/// True when a write into this element will edit text. The `Editable` state is
/// required outside terminals: typing into a read-only page fires shortcuts.
fn is_writable(facts: &Facts) -> bool {
    if !facts.enabled {
        return false;
    }
    if is_terminal(facts) {
        return facts.can_type;
    }
    facts.editable && !facts.read_only && (facts.editable_text || facts.can_type)
}

/// A field whose whole value may be replaced. Web content is left out: it can be
/// a rich editor, and `SetTextContents` would flatten it.
fn is_plain_field(facts: &Facts, text: Option<&str>) -> bool {
    let one_line = match facts.kind {
        Some(Kind::Entry) => !facts.multi_line,
        Some(Kind::Text) => facts.single_line && !facts.multi_line,
        _ => false,
    };
    one_line
        && facts.editable_text
        && !facts.web
        && !facts.xterm
        && text.is_some_and(|text| !text.contains(['\r', '\n']))
}

/// False for text that could act as Return or Tab when typed. U+2028 and U+2029
/// are not control characters but editors break lines on them.
fn is_typable(text: &str) -> bool {
    !text.is_empty() && !contains_control(text) && !text.contains(['\u{2028}', '\u{2029}'])
}

/// UTF-16 offset of a character offset.
fn to_utf16(text: &str, chars: i32) -> Option<i64> {
    let chars = usize::try_from(chars).ok()?;
    let mut units = 0;
    let mut remaining = text.chars();
    for _ in 0..chars {
        units += remaining.next()?.len_utf16();
    }
    Some(units as i64)
}

/// Character offset of a UTF-16 offset.
fn to_chars(text: &str, utf16: i64) -> Option<i32> {
    let byte = utf16_to_byte(text, utf16)?;
    i32::try_from(text[..byte].chars().count()).ok()
}

/// The caret, or the single selection, as start and end character offsets.
fn selection_chars<N: AtSpiNode>(node: &N) -> Option<(i32, i32)> {
    let mut selections = node.selections()?;
    selections.retain(|(start, end)| start != end);
    match selections.as_slice() {
        [] => node.caret().map(|caret| (caret, caret)),
        &[(start, end)] => Some((start.min(end), start.max(end))),
        _ => None,
    }
}

#[derive(Clone)]
pub(crate) struct AtSpiElement<N: AtSpiNode>(pub N);

impl<N: AtSpiNode> AtSpiElement<N> {
    /// Inserts first and deletes the old selection after, so a refused insert
    /// leaves the field as it was.
    fn insert_over_selection(&self, facts: &Facts, string: &str) -> bool {
        let node = &self.0;
        let Some(before) = node.text() else {
            return false;
        };
        let Some((start, end)) = selection_chars(node) else {
            return false;
        };
        let Ok(length) = i32::try_from(string.chars().count()) else {
            return false;
        };
        match node.insert_text(start, string) {
            Wrote::Yes => {}
            Wrote::Unknown => return true,
            // Keys only if the field is visibly untouched.
            Wrote::No => {
                return facts.can_type
                    && node.text().as_deref() == Some(before.as_str())
                    && self.type_keys(facts, string);
            }
        }
        // A failed delete still reports success: the words are in, and a second
        // write would repeat them. Verification then stops the target.
        if start != end && !node.delete_text(start + length, end + length) {
            return true;
        }
        // GTK does not move the caret on InsertText.
        node.set_caret(start + length);
        true
    }

    fn type_keys(&self, facts: &Facts, string: &str) -> bool {
        match self.0.type_string(string) {
            Wrote::Yes => true,
            // A terminal is not verified, so it must report failure.
            Wrote::Unknown => !is_terminal(facts),
            Wrote::No => false,
        }
    }
}

impl<N: AtSpiNode> TextElement for AtSpiElement<N> {
    fn process_id(&self) -> Option<i32> {
        self.0.process_id()
    }

    fn is_terminal_input(&self) -> bool {
        is_terminal(&self.0.facts())
    }

    fn string(&self, attribute: &str) -> Option<String> {
        let facts = self.0.facts();
        match attribute {
            AX_ROLE => Some(
                if is_secure_field(&self.0, &facts) {
                    AX_SECURE_TEXT_FIELD
                } else if is_plain_field(&facts, self.0.text().as_deref()) {
                    AX_TEXT_FIELD
                } else {
                    AX_TEXT_AREA
                }
                .to_string(),
            ),
            AX_VALUE if !is_secure_field(&self.0, &facts) => self.0.text(),
            _ => None,
        }
    }

    fn range(&self, attribute: &str) -> Option<TextRange> {
        if attribute != AX_SELECTED_TEXT_RANGE || is_secure_field(&self.0, &self.0.facts()) {
            return None;
        }
        let text = self.0.text()?;
        let (start, end) = selection_chars(&self.0)?;
        let location = to_utf16(&text, start)?;
        Some(TextRange {
            location,
            length: to_utf16(&text, end)? - location,
        })
    }

    fn is_settable(&self, attribute: &str) -> bool {
        let facts = self.0.facts();
        if is_secure_field(&self.0, &facts) || !is_writable(&facts) {
            return false;
        }
        match attribute {
            AX_SELECTED_TEXT => true,
            AX_VALUE => is_plain_field(&facts, self.0.text().as_deref()),
            _ => false,
        }
    }

    fn set_string(&self, attribute: &str, string: &str) -> bool {
        if !self.is_settable(attribute) {
            return false;
        }
        let facts = self.0.facts();
        match attribute {
            AX_SELECTED_TEXT if !is_typable(string) => false,
            // A terminal owns its cursor, so only keys reach it correctly.
            AX_SELECTED_TEXT if facts.editable_text && !is_terminal(&facts) => {
                self.insert_over_selection(&facts, string)
            }
            AX_SELECTED_TEXT => self.type_keys(&facts, string),
            AX_VALUE => self.0.set_contents(string),
            _ => false,
        }
    }

    fn set_range(&self, attribute: &str, range: TextRange) -> bool {
        if attribute != AX_SELECTED_TEXT_RANGE || range.length != 0 {
            return false;
        }
        let Some(text) = self.0.text() else {
            return false;
        };
        if range.location > utf16_len(&text) as i64 {
            return false;
        }
        to_chars(&text, range.location).is_some_and(|offset| self.0.set_caret(offset))
    }

    fn is_same_element(&self, other: &Self) -> bool {
        self.0.is_same(&other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::NullClock;
    use crate::outcome::{InsertFailure, InsertOutcome};
    use crate::target::TextTarget;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::time::Duration;

    struct State {
        facts: Facts,
        value: Vec<char>,
        caret: i32,
        selection: Option<(i32, i32)>,
        inserts: Wrote,
        keys: Wrote,
        delete_fails: bool,
        typed: String,
        inserted: Vec<(i32, String)>,
        set_values: Vec<String>,
        content_reads: u32,
    }

    #[derive(Clone)]
    struct FakeNode(Rc<RefCell<State>>);

    fn facts(kind: Kind) -> Facts {
        Facts {
            kind: Some(kind),
            editable: true,
            read_only: false,
            enabled: true,
            single_line: true,
            multi_line: false,
            editable_text: true,
            web: false,
            xterm: false,
            can_type: true,
        }
    }

    fn chromium() -> Facts {
        Facts {
            editable_text: false,
            web: true,
            ..facts(Kind::Entry)
        }
    }

    fn terminal() -> Facts {
        Facts {
            editable: false,
            editable_text: false,
            single_line: false,
            ..facts(Kind::Terminal)
        }
    }

    fn node(value: &str, facts: Facts) -> FakeNode {
        FakeNode(Rc::new(RefCell::new(State {
            facts,
            value: value.chars().collect(),
            caret: value.chars().count() as i32,
            selection: None,
            inserts: Wrote::Yes,
            keys: Wrote::Yes,
            delete_fails: false,
            typed: String::new(),
            inserted: Vec::new(),
            set_values: Vec::new(),
            content_reads: 0,
        })))
    }

    impl FakeNode {
        fn value(&self) -> String {
            self.0.borrow().value.iter().collect()
        }

        fn splice(&self, start: i32, end: i32, text: &str) {
            self.0
                .borrow_mut()
                .value
                .splice(start as usize..end as usize, text.chars());
        }
    }

    impl AtSpiNode for FakeNode {
        fn process_id(&self) -> Option<i32> {
            Some(7)
        }
        fn facts(&self) -> Facts {
            self.0.borrow().facts.clone()
        }
        fn text(&self) -> Option<String> {
            self.0.borrow_mut().content_reads += 1;
            Some(self.value())
        }
        fn caret(&self) -> Option<i32> {
            Some(self.0.borrow().caret)
        }
        fn selections(&self) -> Option<Vec<(i32, i32)>> {
            Some(self.0.borrow().selection.into_iter().collect())
        }
        fn set_caret(&self, offset: i32) -> bool {
            let mut s = self.0.borrow_mut();
            s.caret = offset;
            s.selection = None;
            true
        }
        // Like GTK4: the caret and selection stay where they were.
        fn insert_text(&self, offset: i32, text: &str) -> Wrote {
            let outcome = self.0.borrow().inserts;
            if outcome == Wrote::Yes {
                self.splice(offset, offset, text);
                self.0.borrow_mut().inserted.push((offset, text.into()));
            }
            outcome
        }
        fn delete_text(&self, start: i32, end: i32) -> bool {
            if self.0.borrow().delete_fails {
                return false;
            }
            self.splice(start, end, "");
            true
        }
        fn set_contents(&self, text: &str) -> bool {
            let mut s = self.0.borrow_mut();
            s.value = text.chars().collect();
            s.caret = 0;
            s.set_values.push(text.into());
            true
        }
        fn type_string(&self, text: &str) -> Wrote {
            let outcome = self.0.borrow().keys;
            if outcome == Wrote::Yes {
                let (start, end) = selection_chars(self).unwrap();
                self.splice(start, end, text);
                self.set_caret(start + text.chars().count() as i32);
                self.0.borrow_mut().typed.push_str(text);
            }
            outcome
        }
        fn is_same(&self, other: &Self) -> bool {
            Rc::ptr_eq(&self.0, &other.0)
        }
    }

    fn capture(node: &FakeNode) -> Result<TextTarget<AtSpiElement<FakeNode>>, InsertFailure> {
        let element = AtSpiElement(node.clone());
        TextTarget::capture(
            true,
            move || Some(element.clone()),
            || false,
            NullClock,
            vec![Duration::from_millis(1)],
        )
    }

    #[test]
    fn password_or_unknown_role_is_refused_without_reading_content() {
        for kind in [Some(Kind::Password), None] {
            let mut f = facts(Kind::Text);
            f.kind = kind;
            let field = node("hunter2", f);
            assert_eq!(capture(&field).err(), Some(InsertFailure::RejectedSecure));
            assert_eq!(field.0.borrow().content_reads, 0);
        }
    }

    #[test]
    fn masked_text_is_treated_as_a_password() {
        for value in ["••••", "●", "******"] {
            let field = node(value, facts(Kind::Text));
            assert_eq!(capture(&field).err(), Some(InsertFailure::RejectedSecure));
        }
        for value in ["", "a***", "•• ", "*•"] {
            assert!(
                capture(&node(value, facts(Kind::Text))).is_ok(),
                "{value:?}"
            );
        }
        assert!(capture(&node("***", terminal())).is_ok());
    }

    #[test]
    fn a_field_that_turns_into_a_password_field_gets_nothing_more() {
        let field = node("", facts(Kind::Entry));
        let mut target = capture(&field).ok().unwrap();
        field.0.borrow_mut().facts.kind = Some(Kind::Password);
        assert_eq!(
            target.insert("secret"),
            InsertOutcome::Pending(InsertFailure::RejectedSecure)
        );
        assert_eq!(field.value(), "");
    }

    #[test]
    fn chunks_are_inserted_at_character_offsets_and_verified() {
        let field = node("👋", facts(Kind::Text));
        let mut target = capture(&field).ok().unwrap();
        assert!(target.insert("Hola").inserted());
        assert!(target.insert("mundo 🌍").inserted());
        assert!(target.insert("!").inserted());
        assert_eq!(field.value(), "👋Hola mundo 🌍!");
        let offsets: Vec<i32> = field.0.borrow().inserted.iter().map(|i| i.0).collect();
        assert_eq!(offsets, [1, 5, 13]);
        assert!(field.0.borrow().set_values.is_empty());
        assert!(field.0.borrow().typed.is_empty());
    }

    #[test]
    fn a_selection_is_replaced() {
        let field = node("uno 👋 tres", facts(Kind::Text));
        field.0.borrow_mut().selection = Some((4, 5));
        let mut target = capture(&field).ok().unwrap();
        assert!(target.insert("dos").inserted());
        assert_eq!(field.value(), "uno dos tres");
        assert_eq!(field.0.borrow().caret, 7);
    }

    #[test]
    fn a_failed_delete_is_not_followed_by_a_second_write() {
        let field = node("old", facts(Kind::Text));
        field.0.borrow_mut().selection = Some((0, 3));
        field.0.borrow_mut().delete_fails = true;
        let mut target = capture(&field).ok().unwrap();
        let _ = target.insert("new");
        assert!(!target.insert("more").inserted());
        assert_eq!(field.value(), "newold");
        assert!(field.0.borrow().set_values.is_empty());
    }

    #[test]
    fn a_refused_insert_falls_back_to_keys_on_x11_only() {
        let field = node("", facts(Kind::Text));
        field.0.borrow_mut().inserts = Wrote::No;
        assert!(capture(&field).ok().unwrap().insert("Hola").inserted());
        assert_eq!(field.0.borrow().typed, "Hola");

        let mut wayland = facts(Kind::Text);
        wayland.can_type = false;
        let field = node("ab", wayland);
        field.0.borrow_mut().inserts = Wrote::No;
        assert!(capture(&field).ok().unwrap().insert("cd").inserted());
        assert!(field.0.borrow().typed.is_empty());
        assert_eq!(field.0.borrow().set_values, ["ab cd"]);
    }

    #[test]
    fn a_lost_reply_is_never_followed_by_a_second_write() {
        let field = node("", facts(Kind::Text));
        field.0.borrow_mut().inserts = Wrote::Unknown;
        let mut target = capture(&field).ok().unwrap();
        assert!(!target.insert("Hola").inserted());
        assert!(!target.insert("mundo").inserted());
        assert!(field.0.borrow().typed.is_empty());
        assert!(field.0.borrow().set_values.is_empty());
    }

    #[test]
    fn whole_value_is_replaced_on_native_single_line_fields_only() {
        let mut many_lines = facts(Kind::Text);
        many_lines.multi_line = true;
        let mut unknown_lines = facts(Kind::Text);
        unknown_lines.single_line = false;
        let mut web = facts(Kind::Entry);
        web.web = true;
        for f in [many_lines, unknown_lines, web] {
            let element = AtSpiElement(node("ab", f));
            assert!(!element.is_settable(AX_VALUE));
            assert!(element.is_settable(AX_SELECTED_TEXT));
        }
        assert!(AtSpiElement(node("ab", facts(Kind::Entry))).is_settable(AX_VALUE));
    }

    #[test]
    fn fields_without_editable_text_are_typed_into() {
        let field = node("", chromium());
        let mut target = capture(&field).ok().unwrap();
        assert!(target.insert("Hola").inserted());
        assert!(target.insert("mundo").inserted());
        assert_eq!(field.0.borrow().typed, "Hola mundo");

        let mut wayland = chromium();
        wayland.can_type = false;
        assert_eq!(
            capture(&node("", wayland)).err(),
            Some(InsertFailure::NoField)
        );
    }

    #[test]
    fn only_writable_elements_are_captured() {
        let mut page = facts(Kind::Other);
        page.editable = false;
        let mut read_only = facts(Kind::Text);
        read_only.read_only = true;
        let mut disabled = facts(Kind::Entry);
        disabled.enabled = false;
        let mut wayland_terminal = terminal();
        wayland_terminal.can_type = false;
        for f in [page, read_only, disabled, wayland_terminal] {
            assert_eq!(capture(&node("", f)).err(), Some(InsertFailure::NoField));
        }
    }

    #[test]
    fn terminals_are_typed_into_but_never_replaced() {
        let mut xterm = chromium();
        xterm.xterm = true;
        for f in [terminal(), xterm] {
            let term = node("$ ", f);
            let mut target = capture(&term).ok().unwrap();
            assert!(target.insert("ls").inserted());
            assert_eq!(term.0.borrow().typed, "ls");
            term.0.borrow_mut().keys = Wrote::Unknown;
            assert!(!target.insert("pwd").inserted());
            assert!(term.0.borrow().set_values.is_empty());
            assert!(term.0.borrow().inserted.is_empty());
        }
    }

    #[test]
    fn nothing_that_acts_as_return_is_written() {
        for f in [facts(Kind::Text), terminal()] {
            let field = node("", f);
            let element = AtSpiElement(field.clone());
            for text in ["a\n", "a\r", "a\t", "a\u{2028}b", "a\u{2029}", ""] {
                assert!(!element.set_string(AX_SELECTED_TEXT, text), "{text:?}");
            }
            assert_eq!(field.value(), "");
        }
    }

    #[test]
    fn keys_are_synthesized_on_x11_only() {
        assert!(can_synthesize_keys(Some("x11"), None, Some(":0")));
        assert!(can_synthesize_keys(None, Some(""), Some(":0")));
        assert!(!can_synthesize_keys(Some("wayland"), None, Some(":0")));
        assert!(!can_synthesize_keys(None, Some("wayland-0"), Some(":0")));
        assert!(!can_synthesize_keys(Some("tty"), None, None));
    }

    #[test]
    fn offsets_convert_between_characters_and_utf16() {
        assert_eq!(to_utf16("a👋b", 2), Some(3));
        assert_eq!(to_utf16("a👋b", 3), Some(4));
        assert_eq!(to_utf16("a👋b", 4), None);
        assert_eq!(to_utf16("a", -1), None);
        assert_eq!(to_chars("a👋b", 3), Some(2));
        assert_eq!(to_chars("a👋b", 2), None);
    }
}
