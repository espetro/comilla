//! [`UiaNode`] over a real `IUIAutomationElement`, plus the two Win32 calls.

use std::mem::size_of;
use std::rc::Rc;

use uiautomation::patterns::{UITextPattern, UITextRange, UIValuePattern};
use uiautomation::types::{ControlType, TextAttribute, TextPatternRangeEndpoint, TextUnit};
use uiautomation::{UIAutomation, UIElement};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS,
    KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, VIRTUAL_KEY, VK_CONTROL, VK_LWIN, VK_MENU, VK_RWIN,
};
use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use crate::logic::{utf16_len, utf16_to_byte, TextRange};
use crate::uia::{ControlKind, Facts, Sent, UiaNode};

/// Longest document read for caret offsets. Past this the caret is unknown.
const MAX_TEXT: i32 = 1_000_000;

/// A UIA client on this thread.
pub(super) fn automation() -> Option<Rc<UIAutomation>> {
    // `new` initializes COM as multithreaded and fails on a thread that is
    // already single-threaded, as a UI thread is. COM is usable there as is.
    UIAutomation::new()
        .or_else(|_| UIAutomation::new_direct())
        .ok()
        .map(Rc::new)
}

pub(super) fn foreground_pid() -> Option<i32> {
    let mut pid = 0u32;
    // SAFETY: a null window handle is allowed and leaves `pid` at zero; `pid`
    // outlives the call.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut pid)) };
    i32::try_from(pid).ok().filter(|&pid| pid != 0)
}

#[derive(Clone)]
pub(super) struct ComNode {
    automation: Rc<UIAutomation>,
    element: UIElement,
}

impl ComNode {
    /// The focused element, unless it belongs to this process.
    pub(super) fn focused(automation: &Rc<UIAutomation>) -> Option<Self> {
        let node = Self {
            automation: automation.clone(),
            element: automation.get_focused_element().ok()?,
        };
        (node.process_id()? != i32::try_from(std::process::id()).ok()?).then_some(node)
    }

    fn text_pattern(&self) -> Option<UITextPattern> {
        self.element.get_pattern().ok()
    }

    fn value_pattern(&self) -> Option<UIValuePattern> {
        self.element.get_pattern().ok()
    }
}

fn range_text(range: &UITextRange) -> Option<String> {
    let text = range.get_text(MAX_TEXT).ok()?;
    (utf16_len(&text) < MAX_TEXT as usize).then_some(text)
}

impl UiaNode for ComNode {
    fn process_id(&self) -> Option<i32> {
        i32::try_from(self.element.get_process_id().ok()?).ok()
    }

    fn facts(&self) -> Facts {
        let element = &self.element;
        Facts {
            password: element.is_password().ok(),
            kind: match element.get_control_type() {
                Ok(ControlType::Edit) => ControlKind::Edit,
                Ok(ControlType::Document) => ControlKind::Document,
                _ => ControlKind::Other,
            },
            class_name: element.get_classname().unwrap_or_default(),
            framework: element.get_framework_id().unwrap_or_default(),
            enabled: element.is_enabled().unwrap_or(false),
            value_read_only: self.value_pattern().and_then(|p| p.is_readonly().ok()),
            // A range with mixed values is not a bool, which reads as unknown.
            text_read_only: self.text_pattern().and_then(|p| {
                let range = p.get_document_range().ok()?;
                let value = range.get_attribute_value(TextAttribute::IsReadOnly).ok()?;
                value.try_into().ok()
            }),
        }
    }

    fn value(&self) -> Option<String> {
        self.value_pattern()?.get_value().ok()
    }

    fn text(&self) -> Option<String> {
        range_text(&self.text_pattern()?.get_document_range().ok()?)
    }

    fn selection(&self) -> Option<TextRange> {
        let pattern = self.text_pattern()?;
        let [selection] = <[UITextRange; 1]>::try_from(pattern.get_selection().ok()?).ok()?;
        // Each call returns a new range, so moving its end does not touch others.
        let prefix = pattern.get_document_range().ok()?;
        prefix
            .move_endpoint_by_range(
                TextPatternRangeEndpoint::End,
                &selection,
                TextPatternRangeEndpoint::Start,
            )
            .ok()?;
        Some(TextRange {
            location: utf16_len(&range_text(&prefix)?) as i64,
            length: utf16_len(&range_text(&selection)?) as i64,
        })
    }

    fn set_value(&self, value: &str) -> bool {
        self.value_pattern()
            .is_some_and(|p| p.set_value(value).is_ok())
    }

    fn select(&self, range: TextRange) -> bool {
        // UIA moves by characters, not UTF-16 units. The caller reads the
        // selection back, so a provider that counts differently is caught.
        let attempt = || -> Option<()> {
            if range.length != 0 {
                return None;
            }
            let pattern = self.text_pattern()?;
            let text = self.text()?;
            let chars = text[..utf16_to_byte(&text, range.location)?]
                .chars()
                .count();
            let caret = pattern.get_document_range().ok()?;
            let start = pattern.get_document_range().ok()?;
            caret
                .move_endpoint_by_range(
                    TextPatternRangeEndpoint::End,
                    &start,
                    TextPatternRangeEndpoint::Start,
                )
                .ok()?;
            caret
                .move_text(TextUnit::Character, i32::try_from(chars).ok()?)
                .ok()?;
            caret.select().ok()
        };
        attempt().is_some()
    }

    fn type_units(&self, units: &[u16]) -> Sent {
        // A held Ctrl, Alt or Win would turn typed text into shortcuts or menu
        // keys, and SendInput cannot clear the user's modifiers.
        let held = [VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN]
            .iter()
            // SAFETY: takes a virtual-key code and reads keyboard state.
            .any(|key| unsafe { GetAsyncKeyState(i32::from(key.0)) } < 0);
        if held {
            return Sent::Nothing;
        }
        let inputs: Vec<INPUT> = units
            .iter()
            .flat_map(|&unit| {
                [KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP]
                    .map(|flags| unicode_key(unit, flags))
            })
            .collect();
        // One call, so the user's own typing cannot interleave.
        // SAFETY: `inputs` is a slice of initialized keyboard INPUTs.
        let sent = unsafe { SendInput(&inputs, size_of::<INPUT>() as i32) } as usize;
        match sent {
            0 => Sent::Nothing,
            n if n == inputs.len() => Sent::All,
            _ => Sent::Partial,
        }
    }

    fn is_same(&self, other: &Self) -> bool {
        self.automation
            .compare_elements(&self.element, &other.element)
            .unwrap_or(false)
    }
}

/// `VK_PACKET` input: the virtual key is zero, so this can never press Return.
fn unicode_key(unit: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(0),
                wScan: unit,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}
