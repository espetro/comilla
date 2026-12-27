use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    English,
    Spanish,
}

impl Language {
    pub const ALL: [Language; 2] = [Language::English, Language::Spanish];

    pub fn title(self) -> &'static str {
        match self {
            Language::English => "English",
            Language::Spanish => "Spanish",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Language::English => "en",
            Language::Spanish => "es",
        }
    }

    /// Unknown keys follow the Swift `Language(rawValue:) ?? .english` rule.
    pub fn from_key(key: &str) -> Self {
        match key {
            "es" => Language::Spanish,
            _ => Language::English,
        }
    }

    pub fn example(self) -> &'static str {
        match self {
            Language::English => "See you tomorrow.",
            Language::Spanish => "Hasta mañana.",
        }
    }

    pub fn phrase_placeholder(self) -> &'static str {
        match self {
            Language::English => "I’ll be right back.\nCan I call you later?",
            Language::Spanish => "Vuelvo enseguida.\n¿Te puedo llamar luego?",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShortcutPref {
    pub id: String,
    pub label: String,
    /// Human-readable spec parsed by `services::hotkeys` (e.g. "Ctrl+P", "Cmd+P", "Alt+Space").
    pub spec: String,
    pub enabled: bool,
}

impl ShortcutPref {
    pub fn default_slots() -> Vec<ShortcutPref> {
        vec![
            ShortcutPref {
                id: "control".into(),
                label: "Ctrl P".into(),
                spec: "Ctrl+P".into(),
                enabled: true,
            },
            ShortcutPref {
                id: "command".into(),
                label: "⌘P".into(),
                spec: "Cmd+P".into(),
                enabled: true,
            },
        ]
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PhraseList {
    pub lines: Vec<String>,
    pub enabled: bool,
}

impl PhraseList {
    pub const MAX_LINES: usize = 50;
    pub const MAX_LEN: usize = 160;

    pub fn from_text(text: &str, enabled: bool) -> Self {
        let lines: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        let enabled = enabled && !lines.is_empty();
        Self { lines, enabled }
    }

    pub fn to_text(&self) -> String {
        self.lines.join("\n")
    }

    /// Mirrors `Phrases.problem` in `Sources/Comilla/Phrases.swift`.
    pub fn validate(&self, language: Language) -> Option<String> {
        if self.lines.len() > Self::MAX_LINES {
            return Some("Use up to 50 phrases.".into());
        }
        let mut seen = HashSet::new();
        for (i, line) in self.lines.iter().enumerate() {
            if line.chars().count() > Self::MAX_LEN {
                return Some(format!("Shorten phrase {} to 160 characters.", i + 1));
            }
            let Some(norm) = normalize_phrase(language, line) else {
                return Some(format!(
                    "Use words and punctuation in phrase {}. Spell out numbers.",
                    i + 1
                ));
            };
            if !seen.insert(norm) {
                return Some(format!("Phrase {} repeats an earlier phrase.", i + 1));
            }
        }
        None
    }
}

pub(crate) fn normalize_phrase(language: Language, line: &str) -> Option<String> {
    let english = language == Language::English;
    let lowered = line.replace('’', "'").to_lowercase();
    let mut words = String::with_capacity(lowered.len());
    for ch in lowered.chars() {
        let ch = if english { fold_ascii_diacritic(ch) } else { ch };
        let allowed_letter = ch.is_ascii_lowercase()
            || (!english && matches!(ch, 'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü' | 'ñ'));
        if allowed_letter || (english && ch == '\'') {
            words.push(ch);
        } else if ch.is_whitespace() || ch.is_ascii_punctuation() || matches!(ch, '¿' | '¡' | '—' | '–' | '“' | '”' | '…') {
            words.push(' ');
        } else {
            return None;
        }
    }
    if !words.chars().any(|c| c.is_alphabetic()) {
        return None;
    }
    Some(words.split_whitespace().collect::<Vec<_>>().join(" "))
}

fn fold_ascii_diacritic(ch: char) -> char {
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'ñ' => 'n',
        'ç' => 'c',
        other => other,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryPrefs {
    pub record_enabled: bool,
    pub learn_enabled: bool,
}

impl Default for HistoryPrefs {
    fn default() -> Self {
        Self {
            record_enabled: false,
            learn_enabled: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPrefs {
    pub use_custom: bool,
    pub custom_path: Option<String>,
    pub custom_name: Option<String>,
}

impl Default for ModelPrefs {
    fn default() -> Self {
        Self {
            use_custom: false,
            custom_path: None,
            custom_name: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppStoreData {
    pub language: Language,
    pub completed_setup: bool,
    pub shortcuts: Vec<ShortcutPref>,
    pub phrases: BTreeMap<String, PhraseList>,
    pub history: HistoryPrefs,
    pub model: ModelPrefs,
}

impl Default for AppStoreData {
    fn default() -> Self {
        Self {
            language: Language::English,
            completed_setup: false,
            shortcuts: ShortcutPref::default_slots(),
            phrases: BTreeMap::new(),
            history: HistoryPrefs::default(),
            model: ModelPrefs::default(),
        }
    }
}

impl AppStoreData {
    pub fn phrases_for(&self, language: Language) -> PhraseList {
        self.phrases
            .get(language.key())
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_phrases(&mut self, language: Language, list: PhraseList) {
        self.phrases.insert(language.key().to_string(), list);
    }
}

#[derive(Debug, Clone)]
pub struct LocalStore {
    path: PathBuf,
    pub data: AppStoreData,
}

impl LocalStore {
    pub fn default_path() -> PathBuf {
        dirs::data_dir()
            .or_else(dirs::home_dir)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Comilla")
            .join("gpui-shell-prefs.json")
    }

    pub fn load_default() -> Self {
        Self::load_or_import(
            Self::default_path(),
            crate::swift_prefs::defaults_path().as_deref(),
        )
    }

    /// Loads the shell's own file. On first launch only, seeds it from the Swift app's
    /// preferences; after that the shell's choices win.
    pub fn load_or_import(path: PathBuf, swift_plist: Option<&std::path::Path>) -> Self {
        if path.exists() {
            return Self::load_from(path);
        }
        let imported = swift_plist
            .and_then(|plist| crate::swift_prefs::read(plist, dirs::data_dir().as_deref()));
        let Some(data) = imported else {
            return Self::load_from(path);
        };
        let store = Self { path, data };
        match store.save() {
            Ok(()) => eprintln!("comilla: imported settings from the Swift app"),
            Err(err) => eprintln!("comilla: could not save imported settings: {err}"),
        }
        store
    }

    pub fn load_from(path: PathBuf) -> Self {
        let data = fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<AppStoreData>(&raw).ok())
            .unwrap_or_default();
        Self { path, data }
    }

    /// Preferences that are never read or written.
    pub fn in_memory() -> Self {
        Self {
            path: PathBuf::from("/dev/null/comilla-test-prefs.json"),
            data: AppStoreData::default(),
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&self.data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(&self.path, json)
    }

    /// Application Support/Comilla, shared with the Swift app's history and profile.
    pub fn support_dir(&self) -> Option<PathBuf> {
        let parent = self.path.parent()?;
        if parent.as_os_str().is_empty() || parent == std::path::Path::new("/dev/null") {
            None
        } else {
            Some(parent.to_path_buf())
        }
    }

    pub fn history_store(&self) -> Option<crate::history::History> {
        crate::history::History::at(self.support_dir())
    }

    /// Writes a dataset bundle inside `parent` and returns the line to show the user.
    pub fn export_dataset(&self, parent: &std::path::Path) -> String {
        let Some(history) = self.history_store() else {
            return "There is no history folder to export from.".into();
        };
        let prefs = &self.data.history;
        crate::export::export_dataset(
            &history,
            prefs.record_enabled,
            prefs.learn_enabled,
            parent,
        )
        .map_or_else(|err| err.user_message(), |done| done.message())
    }

    pub fn may_learn(&self) -> bool {
        self.data.history.record_enabled && self.data.history.learn_enabled
    }

    /// Deletes history, metrics and the derived profile. Toggles stay as they are,
    /// matching `History.reset` in Swift.
    pub fn reset_history(&mut self) -> std::io::Result<()> {
        if let Some(history) = self.history_store() {
            history.reset()?;
        }
        Ok(())
    }

    pub fn forget_profile(&self) {
        if let Some(history) = self.history_store() {
            history.forget_profile();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_phrase_rules() {
        let ok = PhraseList::from_text("I'll be right back.\nCan I call you later?", true);
        assert_eq!(ok.validate(Language::English), None);
        assert!(ok.enabled);

        let dup = PhraseList::from_text("Hello world\nhello, world!", true);
        assert!(dup.validate(Language::English).unwrap().contains("repeats"));

        let num = PhraseList::from_text("Room 42", true);
        assert!(num.validate(Language::English).unwrap().contains("numbers"));

        let empty = PhraseList::from_text("   \n\n", true);
        assert!(!empty.enabled);
        assert_eq!(empty.validate(Language::English), None);

        let es = PhraseList::from_text("Vuelvo enseguida.\n¿Te puedo llamar luego?", true);
        assert_eq!(es.validate(Language::Spanish), None);
    }

    #[test]
    fn swift_settings_are_imported_only_on_first_launch() {
        let dir = std::env::temp_dir().join(format!("comilla-import-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let swift = dir.join("swift.plist");
        fs::write(
            &swift,
            r#"<plist version="1.0"><dict><key>language</key><string>es</string></dict></plist>"#,
        )
        .unwrap();
        let path = dir.join("prefs.json");

        let mut store = LocalStore::load_or_import(path.clone(), Some(&swift));
        assert_eq!(store.data.language, Language::Spanish);
        store.data.language = Language::English;
        store.save().unwrap();
        let reloaded = LocalStore::load_or_import(path, Some(&swift));
        assert_eq!(reloaded.data.language, Language::English);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn roundtrips_json_store() {
        let dir = std::env::temp_dir().join(format!("comilla-store-test-{}", std::process::id()));
        let path = dir.join("prefs.json");
        let mut store = LocalStore::load_from(path.clone());
        store.data.language = Language::Spanish;
        store.data.set_phrases(
            Language::Spanish,
            PhraseList::from_text("Hasta mañana.", true),
        );
        store.save().unwrap();

        let reloaded = LocalStore::load_from(path);
        assert_eq!(reloaded.data.language, Language::Spanish);
        assert_eq!(
            reloaded.data.phrases_for(Language::Spanish).lines,
            vec!["Hasta mañana."]
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
