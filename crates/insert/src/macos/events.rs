//! CGEvent keyboard path for web editors. Port of `AXTextElement.insertWebText`.
//!
//! Build the full group before posting any keys. A failure must not leave a
//! partial write in the field. Never presses Return: Unicode is attached to an
//! unmapped key (or key 0 for xterm).

use std::ffi::c_void;

use crate::logic::WebKeyStroke;

use super::trust::post_event_access;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebEventError {
    NoPostAccess,
    CreateFailed,
}

#[repr(C)]
struct __CGEvent {
    _data: [u8; 0],
}

type CGEventRef = *mut __CGEvent;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventCreateKeyboardEvent(
        source: *mut c_void,
        virtual_key: u16,
        key_down: bool,
    ) -> CGEventRef;
    fn CGEventSetFlags(event: CGEventRef, flags: u64);
    fn CGEventKeyboardSetUnicodeString(event: CGEventRef, length: usize, string: *const u16);
    fn CGEventPostToPid(pid: i32, event: CGEventRef);
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRelease(cf: *const c_void);
}

struct Event(CGEventRef);

impl Drop for Event {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0 as *const c_void) }
        }
    }
}

fn create_event(stroke: &WebKeyStroke) -> Option<Event> {
    // Nil source matches `CGEvent(keyboardEventSource: nil, ...)`.
    let event = unsafe {
        CGEventCreateKeyboardEvent(std::ptr::null_mut(), stroke.virtual_key, stroke.key_down)
    };
    if event.is_null() {
        return None;
    }
    unsafe {
        CGEventSetFlags(event, 0);
        CGEventKeyboardSetUnicodeString(event, stroke.utf16.len(), stroke.utf16.as_ptr());
    }
    Some(Event(event))
}

/// Create every event first, then post them to `pid`.
pub fn post_web_events(pid: i32, events: &[WebKeyStroke]) -> Result<(), WebEventError> {
    if !post_event_access() {
        return Err(WebEventError::NoPostAccess);
    }
    let mut created = Vec::with_capacity(events.len());
    for stroke in events {
        let event = create_event(stroke).ok_or(WebEventError::CreateFailed)?;
        created.push(event);
    }
    for event in &created {
        unsafe { CGEventPostToPid(pid, event.0) }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logic::web_events_for;

    #[test]
    fn create_events_without_posting() {
        let strokes = web_events_for("Hi", false);
        assert_eq!(strokes.len(), 2);
        for stroke in &strokes {
            let event = create_event(stroke).expect("CGEventCreateKeyboardEvent");
            assert!(!event.0.is_null());
        }
    }
}
