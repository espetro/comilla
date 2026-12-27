//! Pure insertion helpers ported from `TextTarget` in MacIntegration.swift.
//!
//! These do not talk to Accessibility. `cargo test` covers them without TCC.

use crate::element::{AX_SECURE_TEXT_FIELD, AX_SELECTED_TEXT, AX_TEXT_FIELD};

/// UTF-16 range as Accessibility reports it (`CFRange` / `NSRange`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextRange {
    pub location: i64,
    pub length: i64,
}

impl TextRange {
    pub fn caret(location: i64) -> Self {
        Self {
            location,
            length: 0,
        }
    }
}

/// Closing punctuation that should get a leading space before a new word.
/// Matches Swift `".!?,:;)]}”’»"`.
const PREV_NEEDS_SPACE: &str = ".!?,:;)]}”’»";
/// First characters that must not get a leading space after that set.
/// Matches Swift `".!?,:;)]}”’»…"`.
const SKIP_LEADING_SPACE: &str = ".!?,:;)]}”’»…";

pub fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

/// Byte offset of a UTF-16 index, or `None` if it splits a scalar (half a surrogate).
pub fn utf16_to_byte(s: &str, utf16_offset: i64) -> Option<usize> {
    if utf16_offset < 0 {
        return None;
    }
    let mut remaining = utf16_offset as usize;
    for (byte_i, ch) in s.char_indices() {
        if remaining == 0 {
            return Some(byte_i);
        }
        let width = ch.len_utf16();
        if remaining < width {
            return None;
        }
        remaining -= width;
    }
    if remaining == 0 {
        Some(s.len())
    } else {
        None
    }
}

/// Adds a space before `chunk` after a word or punctuation, and a space after
/// it before a word. It changes nothing when it replaces selected text.
///
/// Port of `TextTarget.spaced`.
pub fn spaced(
    chunk: &str,
    value: Option<&str>,
    selection: Option<TextRange>,
    last_typed: Option<char>,
) -> String {
    let Some(first) = chunk.chars().next() else {
        return chunk.to_string();
    };
    let Some(last) = chunk.chars().last() else {
        return chunk.to_string();
    };
    if first.is_whitespace() {
        return chunk.to_string();
    }
    if let Some(selection) = selection {
        if selection.length != 0 || selection.location < 0 {
            return chunk.to_string();
        }
    }
    let mut previous = last_typed;
    let mut next: Option<char> = None;
    if let Some(value) = value {
        let Some(selection) = selection else {
            return chunk.to_string();
        };
        let Some(byte_i) = utf16_to_byte(value, selection.location) else {
            return chunk.to_string();
        };
        previous = value[..byte_i].chars().last();
        next = value[byte_i..].chars().next();
    }
    let mut text = chunk.to_string();
    if let Some(previous) = previous {
        if (previous.is_alphabetic()
            || previous.is_numeric()
            || PREV_NEEDS_SPACE.contains(previous))
            && !SKIP_LEADING_SPACE.contains(first)
        {
            text.insert(0, ' ');
        }
    }
    if let Some(next) = next {
        if (next.is_alphabetic() || next.is_numeric()) && !last.is_whitespace() {
            text.push(' ');
        }
    }
    text
}

fn normalize_nbsp(units: &[u16]) -> Vec<u16> {
    units
        .iter()
        .map(|&u| if u == 0x00A0 { 0x0020 } else { u })
        .collect()
}

/// True when `text` ends at the UTF-16 offset `end` of `value`. Web editors
/// can show a typed space as a no-break space.
pub fn text_ends_at(value: &str, end: i64, text: &str) -> bool {
    if end < 0 {
        return false;
    }
    let utf16: Vec<u16> = value.encode_utf16().collect();
    let inserted: Vec<u16> = text.encode_utf16().collect();
    let end = end as usize;
    if end < inserted.len() || end > utf16.len() {
        return false;
    }
    let start = end - inserted.len();
    normalize_nbsp(&utf16[start..end]) == normalize_nbsp(&inserted)
}

/// Replaces a UTF-16 range. Returns the new value and the caret after the insert.
pub fn replacing(range: TextRange, value: &str, text: &str) -> Option<(String, i64)> {
    if range.location < 0 || range.length < 0 {
        return None;
    }
    let count = utf16_len(value) as i64;
    if range.location > count - range.length {
        return None;
    }
    let start = utf16_to_byte(value, range.location)?;
    let end = utf16_to_byte(value, range.location + range.length)?;
    let mut result = String::with_capacity(value.len() + text.len());
    result.push_str(&value[..start]);
    result.push_str(text);
    result.push_str(&value[end..]);
    Some((result, range.location + utf16_len(text) as i64))
}

pub fn contains_control(text: &str) -> bool {
    text.chars().any(char::is_control)
}

pub fn is_secure(role: Option<&str>, subrole: Option<&str>) -> bool {
    role == Some(AX_SECURE_TEXT_FIELD) || subrole == Some(AX_SECURE_TEXT_FIELD)
}

pub fn can_replace_value(role: Option<&str>, value_settable: bool, terminal: bool) -> bool {
    !terminal && role == Some(AX_TEXT_FIELD) && value_settable
}

pub fn is_usable(
    secure_input: bool,
    role: Option<&str>,
    subrole: Option<&str>,
    selected_text_settable: bool,
    value_settable: bool,
    terminal: bool,
) -> bool {
    if secure_input || is_secure(role, subrole) {
        return false;
    }
    selected_text_settable || can_replace_value(role, value_settable, terminal)
}

pub fn is_web_editor(attribute_names: &[impl AsRef<str>]) -> bool {
    attribute_names.iter().any(|n| {
        let n = n.as_ref();
        n == "AXDOMIdentifier" || n == "AXDOMClassList"
    })
}

pub fn is_terminal_input(dom_class_list: &[impl AsRef<str>]) -> bool {
    dom_class_list
        .iter()
        .any(|c| c.as_ref() == "xterm-helper-textarea")
}

/// One key-down or key-up in the web-editor CGEvent path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebKeyStroke {
    pub key_down: bool,
    pub virtual_key: u16,
    pub utf16: Vec<u16>,
}

/// Unmapped key used for ordinary web fields. xterm needs key 0.
pub const WEB_VIRTUAL_KEY: u16 = 0xffff;
pub const XTERM_VIRTUAL_KEY: u16 = 0;
pub const WEB_UTF16_LIMIT: usize = 20;
pub const XTERM_UTF16_LIMIT: usize = 1;

/// Split `text` into Unicode keyboard events. Never splits a scalar, never
/// presses Return. Port of `AXTextElement.webEvents(for:terminal:)`.
///
/// Event creation itself can still fail on the live CGEvent path; this always
/// produces the planned strokes.
pub fn web_events_for(text: &str, terminal: bool) -> Vec<WebKeyStroke> {
    let limit = if terminal {
        XTERM_UTF16_LIMIT
    } else {
        WEB_UTF16_LIMIT
    };
    let key = if terminal {
        XTERM_VIRTUAL_KEY
    } else {
        WEB_VIRTUAL_KEY
    };
    let mut pieces: Vec<Vec<u16>> = vec![Vec::new()];
    for ch in text.chars() {
        let units = char_to_utf16(ch);
        let last = pieces.last_mut().expect("pieces starts nonempty");
        if !last.is_empty() && last.len() + units.len() > limit {
            pieces.push(Vec::new());
        }
        pieces.last_mut().expect("piece").extend(units);
    }
    let mut events = Vec::with_capacity(pieces.len() * 2);
    for characters in pieces {
        for key_down in [true, false] {
            events.push(WebKeyStroke {
                key_down,
                virtual_key: key,
                utf16: characters.clone(),
            });
        }
    }
    events
}

/// One poll of the caret-verify loop. Port of the body of `TextTarget.confirm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfirmPoll {
    Confirmed { caret: TextRange },
    KeepWaiting,
}

pub fn confirm_poll(
    value: Option<&str>,
    caret: Option<TextRange>,
    text: &str,
    selection: Option<TextRange>,
    before: Option<&str>,
) -> ConfirmPoll {
    let Some(caret) = caret else {
        return ConfirmPoll::KeepWaiting;
    };
    if caret.length != 0 {
        return ConfirmPoll::KeepWaiting;
    }
    let confirmed = if let Some(value) = value {
        let expected_len = before.map(|b| {
            utf16_len(b) as i64 - selection.map(|s| s.length).unwrap_or(0) + utf16_len(text) as i64
        });
        expected_len == Some(utf16_len(value) as i64) && text_ends_at(value, caret.location, text)
    } else {
        before.is_none()
            && Some(caret.location) == selection.map(|s| s.location + utf16_len(text) as i64)
    };
    if confirmed {
        ConfirmPoll::Confirmed { caret }
    } else {
        ConfirmPoll::KeepWaiting
    }
}

/// After the settle loop gave up. Port of the tail of `TextTarget.confirm`.
///
/// `true` means the insert is treated as success but further writes stay stopped.
pub fn confirm_timeout(before: Option<&str>, current_value: Option<&str>) -> bool {
    match before {
        None => true,
        Some(before) => current_value.map(|v| v != before).unwrap_or(false),
    }
}

pub fn uses_web_selected_text(attribute: &str, web_editor: bool) -> bool {
    attribute == AX_SELECTED_TEXT && web_editor
}

fn char_to_utf16(ch: char) -> Vec<u16> {
    let mut buf = [0u16; 2];
    let encoded = ch.encode_utf16(&mut buf);
    encoded.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::AX_VALUE;

    #[test]
    fn spacing_rules_match_swift() {
        let caret = TextRange::caret(2);
        assert_eq!(spaced("x", Some("ab"), Some(caret), None), " x");
        assert_eq!(spaced(".", Some("ab"), Some(caret), None), ".");
        assert_eq!(spaced("x", Some("a "), Some(caret), None), "x");
        assert_eq!(spaced("x", Some(""), Some(TextRange::caret(0)), None), "x");
        assert_eq!(spaced(" x", Some("ab"), Some(caret), None), " x");
        assert_eq!(
            spaced(
                "x",
                Some("ab"),
                Some(TextRange {
                    location: 0,
                    length: 2
                }),
                None
            ),
            "x"
        );
        assert_eq!(spaced("x", Some("ab"), None, None), "x");
        assert_eq!(
            spaced("x", Some("a👋b"), Some(TextRange::caret(1)), None),
            " x"
        );
        assert!(text_ends_at("a\u{A0}x", 3, " x"));
        assert!(!text_ends_at("ab", 2, "abc"));
    }

    #[test]
    fn replacing_uses_utf16_offsets() {
        assert_eq!(
            replacing(TextRange::caret(2), "👋", "x").map(|r| r.0),
            Some("👋x".into())
        );
        let edit = replacing(
            TextRange {
                location: 0,
                length: 2,
            },
            "👋!",
            "hi",
        )
        .unwrap();
        assert_eq!(edit.0, "hi!");
        assert_eq!(edit.1, 2);
        assert_eq!(replacing(TextRange::caret(1), "👋", "x"), None);
        assert_eq!(replacing(TextRange::caret(3), "ab", "x"), None);
        assert_eq!(replacing(TextRange::caret(-1), "ab", "x"), None);
    }

    #[test]
    fn secure_and_role_classification() {
        assert!(is_secure(Some(AX_SECURE_TEXT_FIELD), None));
        assert!(is_secure(Some("AXTextField"), Some(AX_SECURE_TEXT_FIELD)));
        assert!(!is_secure(Some(AX_TEXT_FIELD), None));
        assert!(can_replace_value(Some(AX_TEXT_FIELD), true, false));
        assert!(!can_replace_value(Some("AXTextArea"), true, false));
        assert!(!can_replace_value(Some(AX_TEXT_FIELD), true, true));
        assert!(!is_usable(
            true,
            Some(AX_TEXT_FIELD),
            None,
            true,
            true,
            false
        ));
        assert!(is_usable(
            false,
            Some(AX_TEXT_FIELD),
            None,
            true,
            true,
            false
        ));
        assert!(!is_usable(
            false,
            Some("AXTextArea"),
            None,
            false,
            true,
            false
        ));
        assert!(is_web_editor(&["AXRole", "AXDOMClassList"]));
        assert!(!is_web_editor(&["AXRole", "AXValue"]));
        assert!(is_terminal_input(&["xterm-helper-textarea"]));
        assert!(uses_web_selected_text(AX_SELECTED_TEXT, true));
        assert!(!uses_web_selected_text(AX_VALUE, true));
    }

    #[test]
    fn web_events_keep_words_and_accents_in_order() {
        let text = "¿Qué tal? ¡Estoy aquí! Mañana.";
        for terminal in [false, true] {
            let events = web_events_for(text, terminal);
            let pieces: Vec<String> = if terminal {
                text.chars().map(|c| c.to_string()).collect()
            } else {
                vec![
                    text.chars().take(20).collect(),
                    text.chars().skip(20).collect(),
                ]
            };
            assert_eq!(events.len(), pieces.len() * 2);
            for (index, event) in events.iter().enumerate() {
                assert_eq!(event.key_down, index % 2 == 0);
                assert_eq!(
                    event.virtual_key,
                    if terminal {
                        XTERM_VIRTUAL_KEY
                    } else {
                        WEB_VIRTUAL_KEY
                    }
                );
                let decoded = String::from_utf16(&event.utf16).unwrap();
                assert_eq!(decoded, pieces[index / 2]);
            }
        }
    }

    #[test]
    fn web_events_do_not_split_surrogate_pairs() {
        let events = web_events_for("👋🌍", false);
        // Each emoji is 2 UTF-16 units; limit 20 so both fit in one piece.
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].utf16.len(), 4);
        let terminal = web_events_for("👋", true);
        // Empty-piece rule: a 2-unit emoji still occupies one xterm event.
        assert_eq!(terminal.len(), 2);
        assert_eq!(terminal[0].utf16.len(), 2);
        assert_eq!(terminal[0].virtual_key, XTERM_VIRTUAL_KEY);
    }

    #[test]
    fn confirm_poll_and_timeout() {
        let text = "x";
        let sel = TextRange::caret(2);
        assert_eq!(
            confirm_poll(
                Some("ab x"),
                Some(TextRange::caret(4)),
                " x",
                Some(sel),
                Some("ab")
            ),
            ConfirmPoll::Confirmed {
                caret: TextRange::caret(4)
            }
        );
        assert_eq!(
            confirm_poll(
                Some("ab"),
                Some(TextRange::caret(2)),
                text,
                Some(sel),
                Some("ab")
            ),
            ConfirmPoll::KeepWaiting
        );
        assert_eq!(
            confirm_poll(
                None,
                Some(TextRange::caret(3)),
                "hi",
                Some(TextRange::caret(1)),
                None
            ),
            ConfirmPoll::Confirmed {
                caret: TextRange::caret(3)
            }
        );
        assert!(confirm_timeout(None, None));
        assert!(confirm_timeout(Some("ab"), Some("ab x")));
        assert!(!confirm_timeout(Some("ab"), Some("ab")));
        assert!(!confirm_timeout(Some("ab"), None));
    }

    #[test]
    fn control_characters_detected() {
        assert!(contains_control("send\n"));
        assert!(contains_control("send\r"));
        assert!(contains_control("tab\t"));
        assert!(contains_control("escape\u{1B}"));
        assert!(!contains_control("Hola"));
    }
}
