//! A versioned summary of what this user says often. Built only from the
//! opt-in history; no audio, no video, no window titles. A hint for the
//! decoder, nothing else.
//!
//! Faithful port of `Sources/Comilla/Personalization.swift`. The JSON schema
//! matches so a Swift-written `profile.json` can seed this one.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use serde::de::Deserializer;
use serde::{Deserialize, Serialize};

use crate::history::{atomic_write, set_private, Entry, History};
use crate::store::{Language, LocalStore};

const VERSION: i32 = 1;
const TOP_WORDS: usize = 64;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PersonalizationProfile {
    pub profile_version: i32,
    pub entries: i32,
    pub languages: BTreeMap<String, LanguageProfile>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LanguageProfile {
    #[serde(default)]
    pub words: BTreeMap<String, f64>,
    #[serde(default)]
    pub ngrams: BTreeMap<String, f64>,
    #[serde(default)]
    pub phrases: BTreeMap<String, i32>,
    #[serde(default)]
    pub dictations: i32,
    #[serde(default)]
    pub corrections: i32,
}

impl PersonalizationProfile {
    pub fn empty() -> Self {
        Self {
            profile_version: VERSION,
            entries: 0,
            languages: BTreeMap::new(),
        }
    }
}

impl<'de> Deserialize<'de> for PersonalizationProfile {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            profile_version: Option<i32>,
            entries: Option<i32>,
            languages: Option<BTreeMap<String, LanguageProfile>>,
        }
        let raw = Raw::deserialize(deserializer)?;
        if raw.profile_version != Some(VERSION) {
            return Ok(Self::empty());
        }
        Ok(Self {
            profile_version: VERSION,
            entries: raw.entries.unwrap_or(0),
            languages: raw.languages.unwrap_or_default(),
        })
    }
}

struct Token {
    text: String,
    capitalized: bool,
}

/// Turns history entries into a profile. The rules are small on purpose: what
/// the user spelled out after a wrong reading, and what the user says often
/// enough to look like a name.
pub fn build(entries: &[Entry], saved_phrases: &BTreeMap<String, Vec<String>>) -> PersonalizationProfile {
    let mut words: BTreeMap<String, BTreeMap<String, i32>> = BTreeMap::new();
    let mut ngrams: BTreeMap<String, BTreeMap<String, i32>> = BTreeMap::new();
    let mut phrases: BTreeMap<String, BTreeMap<String, i32>> = BTreeMap::new();
    let mut dictations: BTreeMap<String, i32> = BTreeMap::new();
    let mut corrections: BTreeMap<String, i32> = BTreeMap::new();

    for entry in entries {
        let key = entry.language.as_str();
        let language = Language::from_key(key);
        *dictations.entry(key.to_string()).or_insert(0) += 1;
        *corrections.entry(key.to_string()).or_insert(0) += entry.corrections.len() as i32;

        for correction in &entry.corrections {
            let to = tokens_in(&correction.to, language);
            let from = tokens_in(&correction.from, language);
            let to_text: Vec<&str> = to.iter().map(|t| t.text.as_str()).collect();
            let from_text: Vec<&str> = from.iter().map(|t| t.text.as_str()).collect();
            let known: HashSet<&str> = from_text.iter().copied().collect();
            let pairs: HashSet<String> = from_text
                .windows(2)
                .map(|w| format!("{} {}", w[0], w[1]))
                .collect();
            for pair in to_text.windows(2).map(|w| format!("{} {}", w[0], w[1])) {
                if !pairs.contains(&pair) {
                    *ngrams
                        .entry(key.to_string())
                        .or_default()
                        .entry(pair)
                        .or_insert(0) += 1;
                }
            }
            for token in to_text {
                if !known.contains(token) {
                    *words
                        .entry(key.to_string())
                        .or_default()
                        .entry(token.to_string())
                        .or_insert(0) += 1;
                }
            }
        }

        let final_tokens = tokens_in(&entry.final_text, language);
        for (index, token) in final_tokens.iter().enumerate() {
            if index > 0 && token.capitalized {
                *words
                    .entry(key.to_string())
                    .or_default()
                    .entry(token.text.clone())
                    .or_insert(0) += 1;
            }
        }
        for index in 1..final_tokens.len() {
            if final_tokens[index].capitalized && final_tokens[index - 1].capitalized {
                let pair = format!(
                    "{} {}",
                    final_tokens[index - 1].text, final_tokens[index].text
                );
                *ngrams
                    .entry(key.to_string())
                    .or_default()
                    .entry(pair)
                    .or_insert(0) += 1;
            }
        }

        let text: Vec<&str> = final_tokens.iter().map(|t| t.text.as_str()).collect();
        if let Some(saved) = saved_phrases.get(key) {
            for phrase in saved {
                let wanted: Vec<String> = tokens_in(phrase, language)
                    .into_iter()
                    .map(|t| t.text)
                    .collect();
                if wanted.is_empty() || !contains_seq(&text, &wanted) {
                    continue;
                }
                *phrases
                    .entry(key.to_string())
                    .or_default()
                    .entry(phrase.clone())
                    .or_insert(0) += 1;
            }
        }
    }

    let mut languages: BTreeMap<String, LanguageProfile> = BTreeMap::new();
    for (language, counts) in &words {
        languages.insert(
            language.clone(),
            LanguageProfile {
                words: weights(counts),
                ngrams: weights(ngrams.get(language).unwrap_or(&BTreeMap::new())),
                phrases: phrases.get(language).cloned().unwrap_or_default(),
                dictations: *dictations.get(language).unwrap_or(&0),
                corrections: *corrections.get(language).unwrap_or(&0),
            },
        );
    }
    for (language, counts) in phrases {
        languages.entry(language).or_insert_with(|| LanguageProfile {
            phrases: counts,
            ..LanguageProfile::default()
        });
    }
    PersonalizationProfile {
        profile_version: VERSION,
        entries: entries.len() as i32,
        languages,
    }
}

fn weights(counts: &BTreeMap<String, i32>) -> BTreeMap<String, f64> {
    let Some(&top) = counts.values().max() else {
        return BTreeMap::new();
    };
    if top <= 0 {
        return BTreeMap::new();
    }
    counts
        .iter()
        .map(|(k, &v)| (k.clone(), f64::from(v) / f64::from(top)))
        .collect()
}

fn tokens_in(text: &str, language: Language) -> Vec<Token> {
    let english = language == Language::English;
    let alphabet: HashSet<char> = if english {
        ('a'..='z').collect()
    } else {
        "abcdefghijklmnopqrstuvwxyzáéíóúüñ".chars().collect()
    };
    let mut result = Vec::new();
    let mut current = String::new();
    let mut capitalized = false;

    let flush = |current: &mut String, capitalized: bool, result: &mut Vec<Token>| {
        if current.is_empty() {
            return;
        }
        let mut word = std::mem::take(current);
        if english {
            word = word.chars().map(fold_ascii_diacritic).collect();
        }
        result.push(Token {
            text: word,
            capitalized,
        });
    };

    for mut character in text.chars() {
        if character == '\u{2019}' {
            character = '\'';
        }
        let lower = character.to_lowercase().next().unwrap_or(character);
        if alphabet.contains(&lower) {
            if current.is_empty() {
                capitalized = character.is_uppercase();
            }
            current.push(lower);
        } else if english && character == '\'' && !current.is_empty() {
            current.push('\'');
        } else {
            flush(&mut current, capitalized, &mut result);
        }
    }
    flush(&mut current, capitalized, &mut result);
    result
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

fn contains_seq(text: &[&str], wanted: &[String]) -> bool {
    if wanted.is_empty() || wanted.len() > text.len() {
        return false;
    }
    text.windows(wanted.len())
        .any(|window| window.iter().copied().eq(wanted.iter().map(String::as_str)))
}

struct ProfileVocabulary {
    ids: BTreeMap<String, usize>,
    longest: usize,
}

impl ProfileVocabulary {
    fn from_tokens(tokens: &[String], language: Language) -> Self {
        let ids = tokens
            .iter()
            .enumerate()
            .map(|(index, token)| {
                let key = if token == "<space>" {
                    " ".to_string()
                } else {
                    token.clone()
                };
                (key, index)
            })
            .collect::<BTreeMap<_, _>>();
        let longest = if language == Language::English {
            tokens.iter().map(|t| t.chars().count()).max().unwrap_or(1)
        } else {
            1
        };
        Self { ids, longest }
    }

    fn segments(&self, word: &str, language: Language) -> Option<Vec<usize>> {
        let text = if language == Language::English {
            format!("\u{2581}{}", word.to_uppercase())
        } else {
            word.to_string()
        };
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        let mut result = Vec::new();
        while i < chars.len() {
            let mut len = (chars.len() - i).min(self.longest);
            let mut found = None;
            while len > 0 {
                let prefix: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.ids.get(&prefix) {
                    found = Some(id);
                    break;
                }
                len -= 1;
            }
            let id = found?;
            result.push(id);
            i += len;
        }
        Some(result)
    }
}

impl PersonalizationProfile {
    /// Sparse `id → permille` then a dense vector the decoder can apply.
    /// Empty means stock decode, matching an empty `--bonus` header.
    pub fn bonus_vector(&self, language: Language, tokens: &[String]) -> Vec<i32> {
        let Some(profile) = self.languages.get(language.key()) else {
            return Vec::new();
        };
        if profile.words.is_empty() {
            return Vec::new();
        }
        let vocabulary = ProfileVocabulary::from_tokens(tokens, language);
        let mut merged = profile.words.clone();
        for (pair, weight) in &profile.ngrams {
            for word in pair.split(' ') {
                let entry = merged.entry(word.to_string()).or_insert(0.0);
                *entry = entry.max(*weight);
            }
        }
        let mut ranked: Vec<(&String, &f64)> = merged.iter().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        let mut bonuses: BTreeMap<usize, i32> = BTreeMap::new();
        for (word, weight) in ranked.into_iter().take(TOP_WORDS) {
            let Some(ids) = vocabulary.segments(word, language) else {
                continue;
            };
            let Some(&first) = ids.first() else {
                continue;
            };
            let permille = ((*weight * 1000.0).round() as i32).clamp(0, 1000);
            if permille > 0 {
                let entry = bonuses.entry(first).or_insert(0);
                *entry = (*entry).max(permille);
            }
        }
        if bonuses.is_empty() {
            return Vec::new();
        }
        let mut dense = vec![0i32; tokens.len()];
        for (id, permille) in bonuses {
            if id < dense.len() {
                dense[id] = permille;
            }
        }
        dense
    }
}

/// JSON array (ONNX `tokens.json`) or one token per line (Swift `.txt`).
pub fn load_tokens(path: &Path) -> Option<Vec<String>> {
    let text = std::fs::read_to_string(path).ok()?;
    if let Ok(tokens) = serde_json::from_str::<Vec<String>>(&text) {
        return Some(tokens);
    }
    let tokens: Vec<String> = text
        .split('\n')
        .map(|s| s.trim_end_matches('\r').to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens)
    }
}

pub fn saved_phrases(store: &LocalStore) -> BTreeMap<String, Vec<String>> {
    let mut result = BTreeMap::new();
    for language in Language::ALL {
        let lines = store.data.phrases_for(language).lines;
        if !lines.is_empty() {
            result.insert(language.key().to_string(), lines);
        }
    }
    result
}

pub fn stored(history: &History) -> Option<PersonalizationProfile> {
    let data = std::fs::read(history.profile_path()).ok()?;
    serde_json::from_slice(&data).ok()
}

pub fn store_profile(history: &History, profile: &PersonalizationProfile) -> std::io::Result<()> {
    let value = serde_json::to_value(profile)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let data = serde_json::to_vec(&value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    atomic_write(&history.profile_path(), &data)?;
    set_private(&history.profile_path());
    Ok(())
}

/// Rebuild from history and write `profile.json`. `None` when learning is off.
pub fn profile(history: &History, store: &LocalStore) -> Option<PersonalizationProfile> {
    if !store.may_learn() {
        return None;
    }
    let built = build(&history.entries(), &saved_phrases(store));
    let _ = store_profile(history, &built);
    Some(built)
}

/// Empty when learning is off or the profile has nothing to say.
pub fn bonus_vector(
    history: &History,
    store: &LocalStore,
    language: Language,
    tokens: &[String],
) -> Vec<i32> {
    let Some(built) = profile(history, store) else {
        return Vec::new();
    };
    built.bonus_vector(language, tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{Correction, History};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp() -> (std::path::PathBuf, History, LocalStore) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "comilla-profile-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut store = LocalStore::load_from(dir.join("prefs.json"));
        store.data.history.record_enabled = true;
        store.data.history.learn_enabled = true;
        (dir.clone(), History::new(dir), store)
    }

    fn entry(text: &str, corrections: Vec<Correction>) -> Entry {
        Entry {
            id: "00000000-0000-4000-8000-000000000001".into(),
            ts: "2026-12-22T00:00:00Z".into(),
            language: "en".into(),
            model_version: "en-default@test".into(),
            draft_text: text.into(),
            final_text: text.into(),
            corrections,
            destination_app: None,
            latency_ms: 10,
            insert_ok: true,
        }
    }

    fn vocabulary_lines() -> String {
        "<blank>\n<unk>\n▁HI\n▁I\n'\nM\n▁SAM\n<eos>\n".into()
    }

    fn load_vocab(dir: &std::path::Path, body: &str) -> Vec<String> {
        let file = dir.join("tokens.txt");
        fs::write(&file, body).unwrap();
        load_tokens(&file).unwrap()
    }

    #[test]
    fn builds_words_and_names_from_the_history() {
        let (dir, history, store) = temp();
        history.record(
            true,
            entry(
                "Hello Sam Smith",
                vec![Correction {
                    from: "hello sam".into(),
                    to: "Hello Sam Smith".into(),
                }],
            ),
            1,
            1,
            None,
        );
        let profile = super::profile(&history, &store).unwrap();
        assert_eq!(profile.profile_version, VERSION);
        assert_eq!(profile.entries, 1);
        let english = profile.languages.get("en").unwrap();
        assert_eq!(english.dictations, 1);
        assert_eq!(english.corrections, 1);
        assert_eq!(english.words.get("smith").copied(), Some(1.0));
        assert_eq!(english.words.get("sam").copied(), Some(0.5));
        assert_eq!(english.ngrams.get("sam smith").copied(), Some(1.0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_history_gives_nothing_to_the_decoder() {
        let (dir, history, store) = temp();
        let profile = super::profile(&history, &store).unwrap();
        assert_eq!(profile.entries, 0);
        assert!(profile.languages.is_empty());
        let tokens = load_vocab(&dir, &vocabulary_lines());
        assert!(bonus_vector(&history, &store, Language::English, &tokens).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stores_a_versioned_private_profile() {
        let (dir, history, store) = temp();
        history.record(true, entry("Hello Sam Smith", vec![]), 1, 1, None);
        let _ = super::profile(&history, &store);
        let json = fs::read_to_string(history.profile_path()).unwrap();
        assert!(json.contains("\"profile_version\":1"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(history.profile_path())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn profile_survives_store_round_trip() {
        let (dir, history, store) = temp();
        history.record(true, entry("Hello Sam Smith", vec![]), 1, 1, None);
        let built = super::profile(&history, &store).unwrap();
        let loaded = stored(&history).unwrap();
        assert_eq!(built, loaded);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sends_token_bonuses_in_range() {
        let (dir, history, store) = temp();
        history.record(
            true,
            entry(
                "Hello Sam Smith",
                vec![Correction {
                    from: "hello sam".into(),
                    to: "Hello Sam Smith".into(),
                }],
            ),
            1,
            1,
            None,
        );
        let tokens = load_vocab(&dir, &vocabulary_lines());
        let bonus = bonus_vector(&history, &store, Language::English, &tokens);
        assert_eq!(bonus.len(), tokens.len());
        assert_eq!(bonus[6], 1000);
        assert!(bonus.iter().all(|&v| (0..=1000).contains(&v)));
        assert_eq!(bonus.iter().filter(|&&v| v > 0).count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_array_vocabulary_matches_newline_form() {
        let (dir, history, store) = temp();
        history.record(
            true,
            entry(
                "Hello Sam Smith",
                vec![Correction {
                    from: "hello sam".into(),
                    to: "Hello Sam Smith".into(),
                }],
            ),
            1,
            1,
            None,
        );
        let json = dir.join("tokens.json");
        fs::write(
            &json,
            r#"["<blank>","<unk>","▁HI","▁I","'","M","▁SAM","<eos>"]"#,
        )
        .unwrap();
        let tokens = load_tokens(&json).unwrap();
        let bonus = bonus_vector(&history, &store, Language::English, &tokens);
        assert_eq!(bonus[6], 1000);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn learning_off_means_stock_decode() {
        let (dir, history, mut store) = temp();
        history.record(true, entry("Hello Sam Smith", vec![]), 1, 1, None);
        let tokens = load_vocab(&dir, &vocabulary_lines());
        assert!(!bonus_vector(&history, &store, Language::English, &tokens).is_empty());

        store.data.history.learn_enabled = false;
        assert!(super::profile(&history, &store).is_none());
        history.forget_profile();
        assert!(bonus_vector(&history, &store, Language::English, &tokens).is_empty());
        assert!(!history.profile_path().exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_history_reset_clears_the_profile() {
        let (dir, history, store) = temp();
        history.record(true, entry("Hello Sam Smith", vec![]), 1, 1, None);
        let _ = super::profile(&history, &store);
        assert!(history.profile_path().exists());
        history.reset().unwrap();
        assert!(!history.profile_path().exists());
        assert!(stored(&history).is_none());
        assert!(history.entries().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_profile_from_another_build_reads_as_an_empty_one() {
        let (dir, history, _store) = temp();
        fs::write(
            history.profile_path(),
            r#"{"profile_version":99,"languages":{"en":{"words":{"sam":1.0}}}}"#,
        )
        .unwrap();
        let stored = stored(&history).unwrap();
        assert_eq!(stored.entries, 0);
        assert!(stored.languages.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
