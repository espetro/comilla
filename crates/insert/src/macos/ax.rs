//! `TextElement` backed by a real `AXUIElement`.

use std::ffi::c_void;
use std::ptr;

use accessibility_sys::{
    kAXErrorSuccess, kAXValueTypeCFRange, AXUIElementCopyAttributeNames,
    AXUIElementCopyAttributeValue, AXUIElementCreateApplication, AXUIElementCreateSystemWide,
    AXUIElementGetPid, AXUIElementGetTypeID, AXUIElementIsAttributeSettable, AXUIElementRef,
    AXUIElementSetAttributeValue, AXUIElementSetMessagingTimeout, AXValueCreate, AXValueGetType,
    AXValueGetTypeID, AXValueGetValue, AXValueRef,
};
use core_foundation::array::{CFArray, CFArrayGetCount, CFArrayGetValueAtIndex, CFArrayRef};
use core_foundation::base::{CFGetTypeID, CFRelease, CFType, CFTypeRef, TCFType};
use core_foundation::boolean::CFBoolean;
use core_foundation::string::CFString;

use crate::element::{
    TextElement, AX_DOM_CLASS_LIST, AX_FOCUSED_APPLICATION, AX_FOCUSED_UI_ELEMENT,
    AX_MANUAL_ACCESSIBILITY, AX_ROLE, AX_SELECTED_TEXT_RANGE,
};
use crate::logic::{
    is_terminal_input, is_web_editor, uses_web_selected_text, web_events_for, TextRange,
};
use crate::macos::events::post_web_events;
use crate::macos::trust::post_event_access;
use crate::macos::workspace;

const MESSAGING_TIMEOUT: f32 = 1.0;

#[derive(Debug)]
pub struct AXTextElement {
    raw: AXUIElementRef,
}

impl AXTextElement {
    fn from_owned(raw: AXUIElementRef) -> Option<Self> {
        if raw.is_null() {
            None
        } else {
            unsafe { AXUIElementSetMessagingTimeout(raw, MESSAGING_TIMEOUT) };
            Some(Self { raw })
        }
    }

    /// The focused element of the frontmost app.
    pub fn focused() -> Option<Self> {
        let system_wide = unsafe { AXUIElementCreateSystemWide() };
        if system_wide.is_null() {
            return None;
        }
        unsafe { AXUIElementSetMessagingTimeout(system_wide, MESSAGING_TIMEOUT) };
        let owned_system = Self { raw: system_wide };
        if let Some(app) = copy_element(owned_system.raw, AX_FOCUSED_APPLICATION) {
            return Self::focused_in(app);
        }
        let pid = workspace::frontmost_pid()?;
        let app = unsafe { AXUIElementCreateApplication(pid) };
        Self::focused_in(app)
    }

    /// The focused element inside one app. `app` is +1.
    pub fn focused_in(app: AXUIElementRef) -> Option<Self> {
        let application = Self::from_owned(app)?;
        if let Some(focused) = copy_element(application.raw, AX_FOCUSED_UI_ELEMENT) {
            return Self::from_owned(focused);
        }
        // A newly opened Chromium editor may report no focus until a client
        // reads the application role. Electron also supports an explicit request.
        let _ = application.string(AX_ROLE);
        let key = CFString::new(AX_MANUAL_ACCESSIBILITY);
        let enabled = CFBoolean::true_value();
        unsafe {
            AXUIElementSetAttributeValue(
                application.raw,
                key.as_concrete_TypeRef(),
                enabled.as_CFTypeRef(),
            );
        }
        let focused = copy_element(application.raw, AX_FOCUSED_UI_ELEMENT)?;
        Self::from_owned(focused)
    }

    fn copy_value(&self, attribute: &str) -> Option<CFType> {
        let key = CFString::new(attribute);
        let mut value: CFTypeRef = ptr::null();
        let err = unsafe {
            AXUIElementCopyAttributeValue(self.raw, key.as_concrete_TypeRef(), &mut value)
        };
        if err != kAXErrorSuccess || value.is_null() {
            None
        } else {
            Some(unsafe { CFType::wrap_under_create_rule(value) })
        }
    }

    fn attribute_names(&self) -> Option<Vec<String>> {
        let mut names: CFArrayRef = ptr::null();
        let err = unsafe { AXUIElementCopyAttributeNames(self.raw, &mut names) };
        if err != kAXErrorSuccess || names.is_null() {
            return None;
        }
        Some(cf_strings_from_array(names, true))
    }

    fn is_web_editor(&self) -> bool {
        match self.attribute_names() {
            Some(names) => is_web_editor(&names),
            None => false,
        }
    }

    fn insert_web_text(&self, text: &str) -> bool {
        let Some(pid) = self.process_id() else {
            return false;
        };
        if workspace::frontmost_pid() != Some(pid) || !post_event_access() {
            return false;
        }
        if self.range(AX_SELECTED_TEXT_RANGE).is_none() {
            return false;
        }
        let events = web_events_for(text, self.is_terminal_input());
        post_web_events(pid, &events).is_ok()
    }
}

impl Clone for AXTextElement {
    fn clone(&self) -> Self {
        unsafe {
            core_foundation::base::CFRetain(self.raw as CFTypeRef);
        }
        Self { raw: self.raw }
    }
}

impl Drop for AXTextElement {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { core_foundation::base::CFRelease(self.raw as CFTypeRef) }
            self.raw = ptr::null_mut();
        }
    }
}

impl TextElement for AXTextElement {
    fn process_id(&self) -> Option<i32> {
        let mut pid: libc::pid_t = 0;
        let err = unsafe { AXUIElementGetPid(self.raw, &mut pid) };
        if err == kAXErrorSuccess {
            Some(pid)
        } else {
            None
        }
    }

    fn is_terminal_input(&self) -> bool {
        match self.copy_value(AX_DOM_CLASS_LIST) {
            Some(value) => {
                let classes = cf_string_array(value.as_CFTypeRef());
                is_terminal_input(&classes)
            }
            None => false,
        }
    }

    fn string(&self, attribute: &str) -> Option<String> {
        let value = self.copy_value(attribute)?;
        downcast_string(&value)
    }

    fn range(&self, attribute: &str) -> Option<TextRange> {
        let value = self.copy_value(attribute)?;
        let ptr = value.as_CFTypeRef();
        unsafe {
            if core_foundation::base::CFGetTypeID(ptr) != AXValueGetTypeID() {
                return None;
            }
            let ax_value = ptr as AXValueRef;
            if AXValueGetType(ax_value) != kAXValueTypeCFRange {
                return None;
            }
            let mut range = core_foundation::base::CFRange {
                location: 0,
                length: 0,
            };
            if !AXValueGetValue(
                ax_value,
                kAXValueTypeCFRange,
                &mut range as *mut _ as *mut c_void,
            ) {
                return None;
            }
            Some(TextRange {
                location: range.location as i64,
                length: range.length as i64,
            })
        }
    }

    fn is_settable(&self, attribute: &str) -> bool {
        let key = CFString::new(attribute);
        let mut settable: u8 = 0;
        let err = unsafe {
            AXUIElementIsAttributeSettable(self.raw, key.as_concrete_TypeRef(), &mut settable)
        };
        err == kAXErrorSuccess && settable != 0
    }

    fn set_string(&self, attribute: &str, string: &str) -> bool {
        if uses_web_selected_text(attribute, self.is_web_editor()) {
            return self.insert_web_text(string);
        }
        let key = CFString::new(attribute);
        let value = CFString::new(string);
        let err = unsafe {
            AXUIElementSetAttributeValue(
                self.raw,
                key.as_concrete_TypeRef(),
                value.as_concrete_TypeRef() as CFTypeRef,
            )
        };
        err == kAXErrorSuccess
    }

    fn set_range(&self, attribute: &str, range: TextRange) -> bool {
        let mut cf_range = core_foundation::base::CFRange {
            location: range.location as isize,
            length: range.length as isize,
        };
        let ax_value =
            unsafe { AXValueCreate(kAXValueTypeCFRange, &mut cf_range as *mut _ as *mut c_void) };
        if ax_value.is_null() {
            return false;
        }
        let key = CFString::new(attribute);
        let err = unsafe {
            AXUIElementSetAttributeValue(self.raw, key.as_concrete_TypeRef(), ax_value as CFTypeRef)
        };
        unsafe { core_foundation::base::CFRelease(ax_value as CFTypeRef) };
        err == kAXErrorSuccess
    }

    fn is_same_element(&self, other: &Self) -> bool {
        self.process_id() == other.process_id()
            && unsafe {
                core_foundation::base::CFEqual(self.raw as CFTypeRef, other.raw as CFTypeRef) != 0
            }
    }
}

fn copy_element(parent: AXUIElementRef, attribute: &str) -> Option<AXUIElementRef> {
    let key = CFString::new(attribute);
    let mut value: CFTypeRef = ptr::null();
    let err =
        unsafe { AXUIElementCopyAttributeValue(parent, key.as_concrete_TypeRef(), &mut value) };
    if err != kAXErrorSuccess || value.is_null() {
        return None;
    }
    unsafe {
        if core_foundation::base::CFGetTypeID(value) != AXUIElementGetTypeID() {
            core_foundation::base::CFRelease(value);
            return None;
        }
    }
    Some(value as AXUIElementRef)
}

fn downcast_string(value: &CFType) -> Option<String> {
    let ptr = value.as_CFTypeRef();
    unsafe {
        if core_foundation::base::CFGetTypeID(ptr) != CFString::type_id() {
            return None;
        }
        let s = CFString::wrap_under_get_rule(ptr as _);
        Some(s.to_string())
    }
}

fn cf_string_array(value: CFTypeRef) -> Vec<String> {
    unsafe {
        if CFGetTypeID(value) != CFArray::<*const c_void>::type_id() {
            return Vec::new();
        }
        cf_strings_from_array(value as CFArrayRef, false)
    }
}

fn cf_strings_from_array(array: CFArrayRef, owned: bool) -> Vec<String> {
    let count = unsafe { CFArrayGetCount(array) };
    let mut out = Vec::new();
    for i in 0..count {
        let value = unsafe { CFArrayGetValueAtIndex(array, i) };
        if value.is_null() {
            continue;
        }
        unsafe {
            if CFGetTypeID(value as CFTypeRef) != CFString::type_id() {
                continue;
            }
            let s = CFString::wrap_under_get_rule(value as _);
            out.push(s.to_string());
        }
    }
    if owned {
        unsafe { CFRelease(array as CFTypeRef) };
    }
    out
}
