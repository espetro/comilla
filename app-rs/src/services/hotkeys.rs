use std::collections::HashMap;
use std::str::FromStr;

use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};

use crate::store::ShortcutPref;

/// Result of registering a single shortcut slot.
#[derive(Debug, Clone)]
pub struct RegisterOutcome {
    pub id: String,
    pub conflict: bool,
    pub error: Option<String>,
}

/// Manages OS-level global hotkeys (`global-hotkey` crate: Carbon `RegisterEventHotKey` on macOS,
/// Win32 on Windows, X11/portal on Linux).
pub struct HotkeyService {
    manager: Option<GlobalHotKeyManager>,
    registered: HashMap<String, HotKey>,
    id_to_slot: HashMap<u32, String>,
}

impl HotkeyService {
    pub fn new() -> Self {
        let manager = GlobalHotKeyManager::new().ok();
        Self {
            manager,
            registered: HashMap::new(),
            id_to_slot: HashMap::new(),
        }
    }

    pub fn sync_all(&mut self, prefs: &[ShortcutPref]) -> Vec<RegisterOutcome> {
        // Unregister existing keys first so remaps cleanly replace old bindings.
        if let Some(manager) = &self.manager {
            for (_, hk) in self.registered.drain() {
                let _ = manager.unregister(hk);
            }
        } else {
            self.registered.clear();
        }
        self.id_to_slot.clear();

        let mut outcomes = Vec::with_capacity(prefs.len());
        for pref in prefs {
            if !pref.enabled {
                outcomes.push(RegisterOutcome {
                    id: pref.id.clone(),
                    conflict: false,
                    error: None,
                });
                continue;
            }
            let parsed = match parse_shortcut(&pref.spec) {
                Ok(hk) => hk,
                Err(msg) => {
                    outcomes.push(RegisterOutcome {
                        id: pref.id.clone(),
                        conflict: true,
                        error: Some(msg),
                    });
                    continue;
                }
            };
            let Some(manager) = &self.manager else {
                outcomes.push(RegisterOutcome {
                    id: pref.id.clone(),
                    conflict: true,
                    error: Some("Global hotkeys unavailable in this session.".into()),
                });
                continue;
            };
            match manager.register(parsed) {
                Ok(()) => {
                    self.id_to_slot.insert(parsed.id(), pref.id.clone());
                    self.registered.insert(pref.id.clone(), parsed);
                    outcomes.push(RegisterOutcome {
                        id: pref.id.clone(),
                        conflict: false,
                        error: None,
                    });
                }
                Err(err) => {
                    outcomes.push(RegisterOutcome {
                        id: pref.id.clone(),
                        conflict: true,
                        error: Some(format!("Shortcut unavailable ({err}).")),
                    });
                }
            }
        }
        outcomes
    }

    /// Drains pressed hotkey events (ignores releases so each press toggles once).
    pub fn poll_triggered(&self) -> Vec<String> {
        let mut fired = Vec::new();
        let rx = GlobalHotKeyEvent::receiver();
        while let Ok(ev) = rx.try_recv() {
            if ev.state == HotKeyState::Pressed {
                if let Some(slot_id) = self.id_to_slot.get(&ev.id) {
                    fired.push(slot_id.clone());
                }
            }
        }
        fired
    }
}

impl Drop for HotkeyService {
    fn drop(&mut self) {
        if let Some(manager) = &self.manager {
            for (_, hk) in self.registered.drain() {
                let _ = manager.unregister(hk);
            }
        }
    }
}

/// Parses specs like `"Ctrl+P"`, `"Cmd+P"`, `"Alt+Shift+Space"`, `"⌃P"`, `"⌘P"`.
pub fn parse_shortcut(spec: &str) -> Result<HotKey, String> {
    let normalized = spec
        .trim()
        .replace('⌃', "Ctrl+")
        .replace('⌘', "Cmd+")
        .replace('⌥', "Alt+")
        .replace('⇧', "Shift+");
    let parts: Vec<&str> = normalized
        .split('+')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        return Err("Enter a key combination like Ctrl+P or Cmd+Shift+Space.".into());
    }

    let mut mods = Modifiers::empty();
    let mut key_token: Option<&str> = None;
    for part in parts {
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "cmd" | "command" | "super" | "meta" | "win" => mods |= Modifiers::META,
            "alt" | "opt" | "option" => mods |= Modifiers::ALT,
            "shift" => mods |= Modifiers::SHIFT,
            _ => {
                if key_token.is_some() {
                    return Err(format!("Only one non-modifier key allowed in \"{spec}\"."));
                }
                key_token = Some(part);
            }
        }
    }

    let key_str = key_token.ok_or_else(|| "Include a key after the modifier (e.g. P).".to_string())?;
    let code = parse_key_code(key_str)?;
    let mods_opt = if mods.is_empty() { None } else { Some(mods) };
    Ok(HotKey::new(mods_opt, code))
}

fn parse_key_code(key: &str) -> Result<Code, String> {
    let upper = key.to_ascii_uppercase();
    if upper.len() == 1 {
        let ch = upper.chars().next().unwrap();
        if ch.is_ascii_alphabetic() {
            let name = format!("Key{ch}");
            return Code::from_str(&name).map_err(|_| format!("Unsupported key \"{key}\"."));
        }
        if ch.is_ascii_digit() {
            let name = format!("Digit{ch}");
            return Code::from_str(&name).map_err(|_| format!("Unsupported key \"{key}\"."));
        }
    }
    match upper.as_str() {
        "SPACE" => Ok(Code::Space),
        "ENTER" | "RETURN" => Ok(Code::Enter),
        "TAB" => Ok(Code::Tab),
        "ESC" | "ESCAPE" => Ok(Code::Escape),
        "BACKSPACE" => Ok(Code::Backspace),
        "DELETE" => Ok(Code::Delete),
        "UP" => Ok(Code::ArrowUp),
        "DOWN" => Ok(Code::ArrowDown),
        "LEFT" => Ok(Code::ArrowLeft),
        "RIGHT" => Ok(Code::ArrowRight),
        "SEMICOLON" | ";" => Ok(Code::Semicolon),
        "QUOTE" | "'" => Ok(Code::Quote),
        "COMMA" | "," => Ok(Code::Comma),
        "PERIOD" | "." => Ok(Code::Period),
        "SLASH" | "/" => Ok(Code::Slash),
        "BACKSLASH" | "\\" => Ok(Code::Backslash),
        "MINUS" | "-" => Ok(Code::Minus),
        "EQUAL" | "=" => Ok(Code::Equal),
        "BACKQUOTE" | "`" => Ok(Code::Backquote),
        "[" => Ok(Code::BracketLeft),
        "]" => Ok(Code::BracketRight),
        "HOME" => Ok(Code::Home),
        "END" => Ok(Code::End),
        "PAGEUP" => Ok(Code::PageUp),
        "PAGEDOWN" => Ok(Code::PageDown),
        "NUMPAD0" => Ok(Code::Numpad0),
        "NUMPAD1" => Ok(Code::Numpad1),
        "NUMPAD2" => Ok(Code::Numpad2),
        "NUMPAD3" => Ok(Code::Numpad3),
        "NUMPAD4" => Ok(Code::Numpad4),
        "NUMPAD5" => Ok(Code::Numpad5),
        "NUMPAD6" => Ok(Code::Numpad6),
        "NUMPAD7" => Ok(Code::Numpad7),
        "NUMPAD8" => Ok(Code::Numpad8),
        "NUMPAD9" => Ok(Code::Numpad9),
        "NUMPADDECIMAL" => Ok(Code::NumpadDecimal),
        "NUMPADDIVIDE" => Ok(Code::NumpadDivide),
        "NUMPADMULTIPLY" => Ok(Code::NumpadMultiply),
        "NUMPADSUBTRACT" => Ok(Code::NumpadSubtract),
        "NUMPADADD" => Ok(Code::NumpadAdd),
        "NUMPADENTER" => Ok(Code::NumpadEnter),
        "NUMPADEQUAL" => Ok(Code::NumpadEqual),
        _ => Code::from_str(&upper).map_err(|_| format!("Unsupported key \"{key}\".")),
    }
}

/// Splits a spec into the modifier and key names shown on keycaps, matching `KeyStroke` in
/// `Sources/Comilla/Shortcut.swift` (`("Ctrl", "P")`, `("⌘", "P")`).
pub fn shortcut_parts(spec: &str) -> (String, String) {
    let normalized = spec
        .trim()
        .replace('⌃', "Ctrl+")
        .replace('⌘', "Cmd+")
        .replace('⌥', "Alt+")
        .replace('⇧', "Shift+");
    let (mut ctrl, mut alt, mut shift, mut cmd) = (false, false, false, false);
    let mut key = String::new();
    for part in normalized.split('+').map(str::trim).filter(|s| !s.is_empty()) {
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => ctrl = true,
            "alt" | "opt" | "option" => alt = true,
            "shift" => shift = true,
            "cmd" | "command" | "super" | "meta" | "win" => cmd = true,
            "space" => key = "Space".into(),
            "enter" | "return" => key = "Return".into(),
            "tab" => key = "Tab".into(),
            "delete" | "backspace" => key = "Delete".into(),
            "home" => key = "Home".into(),
            "end" => key = "End".into(),
            "pageup" => key = "Page Up".into(),
            "pagedown" => key = "Page Down".into(),
            "left" => key = "←".into(),
            "right" => key = "→".into(),
            "up" => key = "↑".into(),
            "down" => key = "↓".into(),
            other => key = other.to_ascii_uppercase(),
        }
    }
    let mut symbols = String::new();
    for (on, symbol) in [(alt, '⌥'), (shift, '⇧'), (cmd, '⌘')] {
        if on {
            symbols.push(symbol);
        }
    }
    if ctrl {
        symbols = if symbols.is_empty() {
            "Ctrl".into()
        } else {
            format!("Ctrl {symbols}")
        };
    }
    (symbols, key)
}

pub fn format_shortcut_label(spec: &str) -> String {
    let (symbols, key) = shortcut_parts(spec);
    match symbols.as_str() {
        "Ctrl" => format!("Ctrl {key}"),
        _ => format!("{symbols}{key}"),
    }
}

/// Turns a recorded key press into a spec, with the same rules and messages as the Swift app.
pub fn capture_shortcut(
    (ctrl, alt, shift, cmd): (bool, bool, bool, bool),
    key: &str,
    other_spec: Option<&str>,
) -> Result<String, String> {
    let printable = key.chars().count() == 1
        || matches!(key, "space" | "enter" | "tab" | "backspace" | "delete");
    if printable && !(ctrl || alt || shift || cmd) {
        return Err("Add Control, Option, Shift or Command.".into());
    }
    let mut parts = Vec::new();
    for (on, name) in [(ctrl, "Ctrl"), (alt, "Alt"), (shift, "Shift"), (cmd, "Cmd")] {
        if on {
            parts.push(name.to_string());
        }
    }
    parts.push(key.to_ascii_uppercase());
    let spec = parts.join("+");
    let hotkey = parse_shortcut(&spec)?;
    if other_spec
        .and_then(|other| parse_shortcut(other).ok())
        .is_some_and(|other| other.id() == hotkey.id())
    {
        return Err("That combination is already used.".into());
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_default_and_custom_shortcuts() {
        assert!(parse_shortcut("Ctrl+P").is_ok());
        assert!(parse_shortcut("Cmd+P").is_ok());
        assert!(parse_shortcut("Ctrl+Shift+Space").is_ok());
        assert!(parse_shortcut("⌃P").is_ok());
        assert!(parse_shortcut("⌘P").is_ok());
        assert!(parse_shortcut("Ctrl+").is_err());
        assert!(parse_shortcut("A+B").is_err());
    }

    #[test]
    fn formats_compact_labels() {
        assert_eq!(format_shortcut_label("Ctrl+P"), "Ctrl P");
        assert_eq!(format_shortcut_label("Cmd+P"), "⌘P");
        assert_eq!(format_shortcut_label("alt+shift+space"), "⌥⇧Space");
        assert_eq!(format_shortcut_label("Ctrl+Alt+X"), "Ctrl ⌥X");
    }

    #[test]
    fn recorded_shortcuts_follow_swift_validation() {
        let none = (false, false, false, false);
        let ctrl = (true, false, false, false);
        assert!(capture_shortcut(none, "p", None).is_err());
        assert_eq!(capture_shortcut(none, "f5", None).unwrap(), "F5");
        assert_eq!(capture_shortcut(ctrl, "p", Some("Cmd+P")).unwrap(), "Ctrl+P");
        assert_eq!(
            capture_shortcut(ctrl, "p", Some("Ctrl+P")).unwrap_err(),
            "That combination is already used."
        );
    }
}
