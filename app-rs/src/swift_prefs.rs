//! One-time, read-only import of the SwiftUI app's `UserDefaults`, so switching shells keeps
//! settings. Source: `~/Library/Preferences/app.silentprompt.mac.plist` (the Swift app's bundle
//! identifier). Nothing here ever writes to that domain.

use std::path::{Path, PathBuf};

use plist::{Dictionary, Value};

use crate::services::hotkeys::format_shortcut_label;
use crate::store::{AppStoreData, Language, PhraseList, ShortcutPref};

pub const SWIFT_DEFAULTS_DOMAIN: &str = "app.silentprompt.mac";

pub fn defaults_path() -> Option<PathBuf> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    dirs::home_dir().map(|home| {
        home.join("Library/Preferences")
            .join(format!("{SWIFT_DEFAULTS_DOMAIN}.plist"))
    })
}

/// `None` when the Swift app has left no readable preferences.
pub fn read(plist: &Path, support: Option<&Path>) -> Option<AppStoreData> {
    let value = Value::from_file(plist).ok()?;
    let mut data = import(value.as_dictionary()?);
    if let Some(custom) = support.map(|s| s.join("Comilla/Models/custom-en-v1")) {
        if let Ok(name) = std::fs::read_to_string(custom.join("name.txt")) {
            data.model.custom_name = Some(name.trim().to_string());
            data.model.custom_path =
                Some(custom.join("en.safetensors").to_string_lossy().into_owned());
        }
    }
    Some(data)
}

fn import(defaults: &Dictionary) -> AppStoreData {
    let mut data = AppStoreData::default();
    let flag = |key: &str| defaults.get(key).and_then(boolean);

    if let Some("es") = defaults.get("language").and_then(Value::as_string) {
        data.language = Language::Spanish;
    }
    data.completed_setup = flag("completedSetup").unwrap_or(false);
    data.history.record_enabled = flag("recordHistory").unwrap_or(false);
    data.history.learn_enabled = flag("learnFromHistory").unwrap_or(false);
    data.model.use_custom = flag("useCustomEnglish").unwrap_or(false);

    for language in Language::ALL {
        let key = language.key();
        if let Some(text) = defaults
            .get(&format!("phrases.{key}"))
            .and_then(Value::as_string)
        {
            let enabled = flag(&format!("match.{key}")).unwrap_or(false);
            data.set_phrases(language, PhraseList::from_text(text, enabled));
        }
    }

    // `shortcutOff` alone predates the second shortcut and turned everything off.
    let legacy_off = flag("shortcutOff").unwrap_or(false);
    let off = [flag("controlShortcutOff").unwrap_or(legacy_off), legacy_off];
    let (first, second) = resolve(
        stroke(defaults, "dictationShortcut"),
        stroke(defaults, "dictationShortcutSecondary"),
    );
    for ((slot, stroke), off) in data.shortcuts.iter_mut().zip([first, second]).zip(off) {
        apply(slot, stroke);
        slot.enabled = !off;
    }
    data
}

fn apply(slot: &mut ShortcutPref, stroke: KeyStroke) {
    if let Some(spec) = stroke.spec() {
        slot.label = format_shortcut_label(&spec);
        slot.spec = spec;
    }
}

fn boolean(value: &Value) -> Option<bool> {
    value
        .as_boolean()
        .or_else(|| value.as_signed_integer().map(|n| n != 0))
}

const CMD: u32 = 256;
const SHIFT: u32 = 512;
const OPTION: u32 = 2048;
const CONTROL: u32 = 4096;

/// Carbon modifier mask plus virtual key code, as `KeyStroke` in `Shortcut.swift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KeyStroke {
    modifiers: u32,
    key_code: u32,
}

const CONTROL_P: KeyStroke = KeyStroke {
    modifiers: CONTROL,
    key_code: 35,
};
const COMMAND_P: KeyStroke = KeyStroke {
    modifiers: CMD,
    key_code: 35,
};

impl KeyStroke {
    fn is_bare_printable(self) -> bool {
        self.modifiers & (CMD | SHIFT | OPTION | CONTROL) == 0 && is_printable(self.key_code)
    }

    /// The spec `services::hotkeys` parses, or `None` for keys it cannot register.
    fn spec(self) -> Option<String> {
        let key = key_token(self.key_code)?;
        let mut parts: Vec<&str> = [
            (CONTROL, "Ctrl"),
            (OPTION, "Alt"),
            (SHIFT, "Shift"),
            (CMD, "Cmd"),
        ]
        .into_iter()
        .filter(|(mask, _)| self.modifiers & mask != 0)
        .map(|(_, name)| name)
        .collect();
        parts.push(key);
        Some(parts.join("+"))
    }
}

fn stroke(defaults: &Dictionary, key: &str) -> Option<KeyStroke> {
    let dictionary = defaults.get(key)?.as_dictionary()?;
    let int = |name: &str| {
        dictionary
            .get(name)
            .and_then(Value::as_signed_integer)
            .and_then(|n| u32::try_from(n).ok())
    };
    Some(KeyStroke {
        modifiers: int("modifiers")?,
        key_code: int("keyCode")?,
    })
}

fn resolve(primary: Option<KeyStroke>, secondary: Option<KeyStroke>) -> (KeyStroke, KeyStroke) {
    let mut first = primary.unwrap_or(CONTROL_P);
    let mut second = secondary.unwrap_or(COMMAND_P);
    if first.is_bare_printable() {
        first = CONTROL_P;
    }
    if second.is_bare_printable() || second == first {
        second = COMMAND_P;
    }
    if first == second {
        first = CONTROL_P;
    }
    (first, second)
}

fn is_printable(code: u32) -> bool {
    matches!(code, 0..=50 | 51 | 65 | 67 | 69 | 75 | 76 | 78 | 81..=89 | 91 | 92)
}

/// Carbon virtual key code to the name `parse_shortcut` understands.
fn key_token(code: u32) -> Option<&'static str> {
    Some(match code {
        0 => "A",
        1 => "S",
        2 => "D",
        3 => "F",
        4 => "H",
        5 => "G",
        6 => "Z",
        7 => "X",
        8 => "C",
        9 => "V",
        11 => "B",
        12 => "Q",
        13 => "W",
        14 => "E",
        15 => "R",
        16 => "Y",
        17 => "T",
        18 => "1",
        19 => "2",
        20 => "3",
        21 => "4",
        22 => "6",
        23 => "5",
        24 => "=",
        25 => "9",
        26 => "7",
        27 => "-",
        28 => "8",
        29 => "0",
        30 => "]",
        31 => "O",
        32 => "U",
        33 => "[",
        34 => "I",
        35 => "P",
        36 => "Return",
        37 => "L",
        38 => "J",
        39 => "'",
        40 => "K",
        41 => ";",
        42 => "\\",
        43 => ",",
        44 => "/",
        45 => "N",
        46 => "M",
        47 => ".",
        48 => "Tab",
        49 => "Space",
        50 => "`",
        // Carbon "Delete" is backspace; 117 is forward delete.
        51 => "Backspace",
        117 => "Delete",
        122 => "F1",
        120 => "F2",
        99 => "F3",
        118 => "F4",
        96 => "F5",
        97 => "F6",
        98 => "F7",
        100 => "F8",
        101 => "F9",
        109 => "F10",
        103 => "F11",
        111 => "F12",
        105 => "F13",
        107 => "F14",
        113 => "F15",
        106 => "F16",
        64 => "F17",
        79 => "F18",
        80 => "F19",
        90 => "F20",
        115 => "Home",
        119 => "End",
        116 => "PageUp",
        121 => "PageDown",
        123 => "Left",
        124 => "Right",
        125 => "Down",
        126 => "Up",
        82 => "Numpad0",
        83 => "Numpad1",
        84 => "Numpad2",
        85 => "Numpad3",
        86 => "Numpad4",
        87 => "Numpad5",
        88 => "Numpad6",
        89 => "Numpad7",
        91 => "Numpad8",
        92 => "Numpad9",
        65 => "NumpadDecimal",
        75 => "NumpadDivide",
        67 => "NumpadMultiply",
        78 => "NumpadSubtract",
        69 => "NumpadAdd",
        76 => "NumpadEnter",
        81 => "NumpadEqual",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::hotkeys::parse_shortcut;

    const FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
  <key>language</key><string>es</string>
  <key>completedSetup</key><true/>
  <key>recordHistory</key><true/>
  <key>learnFromHistory</key><false/>
  <key>useCustomEnglish</key><true/>
  <key>phrases.es</key><string>Hasta mañana.
Vuelvo enseguida.</string>
  <key>match.es</key><true/>
  <key>phrases.en</key><string>See you.</string>
  <key>dictationShortcut</key>
  <dict><key>modifiers</key><integer>4608</integer><key>keyCode</key><integer>49</integer></dict>
  <key>shortcutOff</key><true/>
  <key>controlShortcutOff</key><false/>
</dict></plist>"#;

    #[test]
    fn imports_the_swift_apps_settings() {
        let dir = std::env::temp_dir().join(format!("comilla-prefs-test-{}", std::process::id()));
        let custom = dir.join("Comilla/Models/custom-en-v1");
        std::fs::create_dir_all(&custom).unwrap();
        std::fs::write(custom.join("name.txt"), "mine.safetensors\n").unwrap();
        let path = dir.join("swift.plist");
        std::fs::write(&path, FIXTURE).unwrap();

        let data = read(&path, Some(&dir)).unwrap();
        assert_eq!(data.language, Language::Spanish);
        assert!(data.completed_setup);
        assert!(data.history.record_enabled && !data.history.learn_enabled);
        assert!(data.model.use_custom);
        assert_eq!(data.model.custom_name.as_deref(), Some("mine.safetensors"));
        let spanish = data.phrases_for(Language::Spanish);
        assert_eq!(spanish.lines.len(), 2);
        assert!(spanish.enabled);
        assert!(!data.phrases_for(Language::English).enabled);
        assert_eq!(data.shortcuts[0].spec, "Ctrl+Shift+Space");
        assert_eq!(data.shortcuts[0].label, "Ctrl ⇧Space");
        assert!(data.shortcuts[0].enabled);
        assert_eq!(data.shortcuts[1].spec, "Cmd+P");
        assert!(!data.shortcuts[1].enabled);
        // Read only: the source is untouched.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), FIXTURE);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_imports_nothing() {
        assert!(read(Path::new("/nonexistent/swift.plist"), None).is_none());
    }

    #[test]
    fn legacy_off_flag_disables_both_shortcuts() {
        let mut defaults = Dictionary::new();
        defaults.insert("shortcutOff".into(), Value::Boolean(true));
        assert!(import(&defaults).shortcuts.iter().all(|s| !s.enabled));
    }

    #[test]
    fn invalid_strokes_fall_back_like_swift() {
        let bare_p = KeyStroke {
            modifiers: 0,
            key_code: 35,
        };
        assert_eq!(resolve(Some(bare_p), None), (CONTROL_P, COMMAND_P));
        assert_eq!(resolve(Some(COMMAND_P), None), (CONTROL_P, COMMAND_P));
        assert_eq!(resolve(None, Some(CONTROL_P)), (CONTROL_P, COMMAND_P));
    }

    #[test]
    fn every_mapped_key_can_be_registered() {
        for code in 0..=127 {
            if let Some(key) = key_token(code) {
                assert!(
                    parse_shortcut(&format!("Cmd+{key}")).is_ok(),
                    "{code} {key}"
                );
            }
        }
    }
}
