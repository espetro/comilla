//! Fake [`TextElement`] for tests. Mirrors `FakeElement` in MacIntegrationTests.swift.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use crate::element::{
    TextElement, AX_ROLE, AX_SELECTED_TEXT, AX_SELECTED_TEXT_RANGE, AX_TEXT_FIELD, AX_VALUE,
};
use crate::logic::{replacing, TextRange};

#[derive(Clone)]
pub struct FakeElement {
    inner: Rc<RefCell<FakeInner>>,
}

struct FakeInner {
    attributes: std::collections::HashMap<String, String>,
    selection: Option<TextRange>,
    settable: HashSet<String>,
    applies_selected_text: bool,
    rejects_selected_text: bool,
    selected_text_delay: i32,
    moves_caret: bool,
    conceals_value: bool,
    pending: Option<String>,
    writes: Vec<String>,
    is_terminal_input: bool,
    terminal_text: String,
    process_id: Option<i32>,
}

impl Default for FakeElement {
    fn default() -> Self {
        Self::new("")
    }
}

impl FakeElement {
    pub fn new(value: &str) -> Self {
        Self::with_selection(
            value,
            TextRange::caret(crate::logic::utf16_len(value) as i64),
        )
    }

    pub fn with_selection(value: &str, selection: TextRange) -> Self {
        let mut attributes = std::collections::HashMap::new();
        attributes.insert(AX_ROLE.to_string(), AX_TEXT_FIELD.to_string());
        attributes.insert(AX_VALUE.to_string(), value.to_string());
        let mut settable = HashSet::new();
        settable.insert(AX_SELECTED_TEXT.to_string());
        settable.insert(AX_VALUE.to_string());
        settable.insert(AX_SELECTED_TEXT_RANGE.to_string());
        Self {
            inner: Rc::new(RefCell::new(FakeInner {
                attributes,
                selection: Some(selection),
                settable,
                applies_selected_text: true,
                rejects_selected_text: false,
                selected_text_delay: 0,
                moves_caret: true,
                conceals_value: false,
                pending: None,
                writes: Vec::new(),
                is_terminal_input: false,
                terminal_text: String::new(),
                process_id: Some(42),
            })),
        }
    }

    pub fn value(&self) -> Option<String> {
        if self.inner.borrow().conceals_value {
            return None;
        }
        self.inner.borrow().attributes.get(AX_VALUE).cloned()
    }

    pub fn hidden_value(&self) -> String {
        self.inner
            .borrow()
            .attributes
            .get(AX_VALUE)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_value(&self, value: &str) {
        self.inner
            .borrow_mut()
            .attributes
            .insert(AX_VALUE.to_string(), value.to_string());
    }

    pub fn writes(&self) -> Vec<String> {
        self.inner.borrow().writes.clone()
    }

    pub fn terminal_text(&self) -> String {
        self.inner.borrow().terminal_text.clone()
    }

    pub fn selection(&self) -> Option<TextRange> {
        self.inner.borrow().selection
    }

    pub fn set_selection(&self, selection: TextRange) {
        self.inner.borrow_mut().selection = Some(selection);
    }

    pub fn set_terminal(&self, terminal: bool) {
        self.inner.borrow_mut().is_terminal_input = terminal;
    }

    pub fn set_role(&self, role: &str) {
        self.inner
            .borrow_mut()
            .attributes
            .insert(AX_ROLE.to_string(), role.to_string());
    }

    pub fn set_subrole(&self, subrole: Option<&str>) {
        let mut inner = self.inner.borrow_mut();
        if let Some(subrole) = subrole {
            inner
                .attributes
                .insert(crate::element::AX_SUBROLE.to_string(), subrole.to_string());
        } else {
            inner.attributes.remove(crate::element::AX_SUBROLE);
        }
    }

    pub fn set_settable_selected_text(&self, settable: bool) {
        let mut inner = self.inner.borrow_mut();
        if settable {
            inner.settable.insert(AX_SELECTED_TEXT.to_string());
        } else {
            inner.settable.remove(AX_SELECTED_TEXT);
        }
    }

    pub fn set_rejects_selected_text(&self, rejects: bool) {
        self.inner.borrow_mut().rejects_selected_text = rejects;
    }

    pub fn set_applies_selected_text(&self, applies: bool) {
        self.inner.borrow_mut().applies_selected_text = applies;
    }

    pub fn set_selected_text_delay(&self, delay: i32) {
        self.inner.borrow_mut().selected_text_delay = delay;
    }

    pub fn set_moves_caret(&self, moves: bool) {
        self.inner.borrow_mut().moves_caret = moves;
    }

    pub fn set_conceals_value(&self, conceals: bool) {
        self.inner.borrow_mut().conceals_value = conceals;
    }

    pub fn clear_settable(&self) {
        self.inner.borrow_mut().settable.clear();
    }

    pub fn apply(&self, text: &str) {
        let mut inner = self.inner.borrow_mut();
        let selection = inner.selection.expect("selection");
        let value = inner.attributes.get(AX_VALUE).cloned().unwrap_or_default();
        let edit = replacing(selection, &value, text).expect("valid range");
        inner.attributes.insert(AX_VALUE.to_string(), edit.0);
        if inner.moves_caret {
            inner.selection = Some(TextRange::caret(edit.1));
        }
    }
}

impl TextElement for FakeElement {
    fn process_id(&self) -> Option<i32> {
        self.inner.borrow().process_id
    }

    fn is_terminal_input(&self) -> bool {
        self.inner.borrow().is_terminal_input
    }

    fn string(&self, attribute: &str) -> Option<String> {
        let mut inner = self.inner.borrow_mut();
        if attribute == AX_VALUE && inner.conceals_value {
            return None;
        }
        if attribute == AX_SELECTED_TEXT {
            if let (Some(value), Some(selection)) =
                (inner.attributes.get(AX_VALUE).cloned(), inner.selection)
            {
                let utf16: Vec<u16> = value.encode_utf16().collect();
                let start = selection.location as usize;
                let end = start + selection.length as usize;
                if start <= utf16.len() && end <= utf16.len() {
                    return Some(String::from_utf16_lossy(&utf16[start..end]));
                }
            }
        }
        if attribute == AX_VALUE {
            if let Some(text) = inner.pending.clone() {
                if inner.selected_text_delay > 0 {
                    inner.selected_text_delay -= 1;
                } else {
                    inner.pending = None;
                    drop(inner);
                    self.apply(&text);
                    inner = self.inner.borrow_mut();
                }
            }
        }
        inner.attributes.get(attribute).cloned()
    }

    fn range(&self, attribute: &str) -> Option<TextRange> {
        if attribute == AX_SELECTED_TEXT_RANGE {
            self.inner.borrow().selection
        } else {
            None
        }
    }

    fn is_settable(&self, attribute: &str) -> bool {
        self.inner.borrow().settable.contains(attribute)
    }

    fn set_string(&self, attribute: &str, string: &str) -> bool {
        let mut inner = self.inner.borrow_mut();
        if !inner.settable.contains(attribute) {
            return false;
        }
        inner.writes.push(attribute.to_string());
        if attribute == AX_SELECTED_TEXT {
            if inner.rejects_selected_text {
                return false;
            }
            if inner.is_terminal_input {
                inner.terminal_text.push_str(string);
                inner.selection = Some(TextRange::caret(0));
                return true;
            }
            if !inner.applies_selected_text {
                return true;
            }
            if inner.selected_text_delay > 0 {
                inner.pending = Some(string.to_string());
            } else {
                drop(inner);
                self.apply(string);
            }
            return true;
        }
        inner
            .attributes
            .insert(attribute.to_string(), string.to_string());
        true
    }

    fn set_range(&self, attribute: &str, range: TextRange) -> bool {
        if attribute != AX_SELECTED_TEXT_RANGE {
            return false;
        }
        self.inner.borrow_mut().selection = Some(range);
        true
    }

    fn is_same_element(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }
}
