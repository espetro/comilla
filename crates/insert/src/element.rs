//! Minimum Accessibility surface that [`crate::target::TextTarget`] needs.
//! Tests use a fake; macOS uses `AXUIElement`.

use crate::logic::TextRange;

pub const AX_ROLE: &str = "AXRole";
pub const AX_SUBROLE: &str = "AXSubrole";
pub const AX_VALUE: &str = "AXValue";
pub const AX_SELECTED_TEXT: &str = "AXSelectedText";
pub const AX_SELECTED_TEXT_RANGE: &str = "AXSelectedTextRange";
pub const AX_TEXT_FIELD: &str = "AXTextField";
pub const AX_TEXT_AREA: &str = "AXTextArea";
pub const AX_SECURE_TEXT_FIELD: &str = "AXSecureTextField";
pub const AX_FOCUSED_UI_ELEMENT: &str = "AXFocusedUIElement";
pub const AX_FOCUSED_APPLICATION: &str = "AXFocusedApplication";
pub const AX_DOM_IDENTIFIER: &str = "AXDOMIdentifier";
pub const AX_DOM_CLASS_LIST: &str = "AXDOMClassList";
pub const AX_MANUAL_ACCESSIBILITY: &str = "AXManualAccessibility";

/// The focused text element. Implementations may use interior mutability.
pub trait TextElement: Clone {
    fn process_id(&self) -> Option<i32>;
    fn is_terminal_input(&self) -> bool;
    fn string(&self, attribute: &str) -> Option<String>;
    fn range(&self, attribute: &str) -> Option<TextRange>;
    fn is_settable(&self, attribute: &str) -> bool;
    fn set_string(&self, attribute: &str, string: &str) -> bool;
    fn set_range(&self, attribute: &str, range: TextRange) -> bool;
    fn is_same_element(&self, other: &Self) -> bool;
}

pub fn selection_range<E: TextElement>(element: &E) -> Option<TextRange> {
    element.range(AX_SELECTED_TEXT_RANGE)
}
