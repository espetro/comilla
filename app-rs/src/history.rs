//! Opt-in dictation history. Text metadata only: never video, frames, pixels
//! or window titles. Nothing here leaves the Mac.
//!
//! `history.jsonl` is append-only. A later change to a dictation appends a new
//! line with the same `id`, and the last line for an `id` wins. The JSON
//! schema matches `Sources/Comilla/History.swift` so a Swift-written log can
//! seed this store.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

const JSONL: &str = "history.jsonl";
const METRICS: &str = "metrics.json";
const PROFILE: &str = "profile.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Correction {
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub ts: String,
    pub language: String,
    #[serde(rename = "model_version")]
    pub model_version: String,
    #[serde(rename = "draft_text")]
    pub draft_text: String,
    #[serde(rename = "final_text")]
    pub final_text: String,
    #[serde(default)]
    pub corrections: Vec<Correction>,
    #[serde(rename = "destination_app", default, skip_serializing_if = "Option::is_none")]
    pub destination_app: Option<String>,
    #[serde(rename = "latency_ms")]
    pub latency_ms: i32,
    #[serde(rename = "insert_ok")]
    pub insert_ok: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertFailure {
    NoAccess,
    NoField,
    Rejected,
}

impl InsertFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoAccess => "no_access",
            Self::NoField => "no_field",
            Self::Rejected => "rejected",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Metrics {
    pub dictations: i32,
    pub drafts: i32,
    pub finals: i32,
    #[serde(rename = "insert_failures", default)]
    pub insert_failures: BTreeMap<String, i32>,
    #[serde(rename = "app_successes", default)]
    pub app_successes: BTreeMap<String, i32>,
}

/// Files under Application Support/Comilla. Recording is best-effort: a full
/// disk must never interrupt dictation.
#[derive(Debug, Clone)]
pub struct History {
    folder: PathBuf,
}

impl History {
    pub fn new(folder: PathBuf) -> Self {
        Self { folder }
    }

    /// `None` when the prefs path cannot hold files (in-memory tests).
    pub fn at(folder: Option<PathBuf>) -> Option<Self> {
        folder.map(Self::new)
    }

    fn log_path(&self) -> PathBuf {
        self.folder.join(JSONL)
    }

    fn metrics_path(&self) -> PathBuf {
        self.folder.join(METRICS)
    }

    pub fn profile_path(&self) -> PathBuf {
        self.folder.join(PROFILE)
    }

    pub fn entries(&self) -> Vec<Entry> {
        let Ok(data) = fs::read(self.log_path()) else {
            return Vec::new();
        };
        let mut entries: Vec<Entry> = Vec::new();
        let mut index: BTreeMap<String, usize> = BTreeMap::new();
        for line in data.split(|b| *b == b'\n') {
            if line.is_empty() {
                continue;
            }
            let Ok(entry) = serde_json::from_slice::<Entry>(line) else {
                continue;
            };
            if let Some(&i) = index.get(&entry.id) {
                entries[i] = entry;
            } else {
                index.insert(entry.id.clone(), entries.len());
                entries.push(entry);
            }
        }
        entries
    }

    pub fn metrics(&self) -> Metrics {
        let Ok(data) = fs::read(self.metrics_path()) else {
            return Metrics::default();
        };
        serde_json::from_slice(&data).unwrap_or_default()
    }

    pub fn record(
        &self,
        enabled: bool,
        entry: Entry,
        drafts: i32,
        finals: i32,
        failure: Option<InsertFailure>,
    ) {
        if !enabled || self.append(&entry).is_err() {
            return;
        }
        let insert_ok = entry.insert_ok;
        let app = entry.destination_app.clone();
        self.count(|metrics| {
            metrics.dictations += 1;
            metrics.drafts += drafts;
            metrics.finals += finals;
            if let Some(failure) = failure {
                *metrics
                    .insert_failures
                    .entry(failure.as_str().to_string())
                    .or_insert(0) += 1;
            }
            if insert_ok {
                if let Some(app) = app {
                    *metrics.app_successes.entry(app).or_insert(0) += 1;
                }
            }
        });
    }

    /// The user inserted held words after review. `reviewed` differs from
    /// `held` only if the user edited the words first.
    pub fn inserted(
        &self,
        enabled: bool,
        mut entry: Entry,
        held: &str,
        reviewed: &str,
        app: Option<String>,
    ) {
        if !enabled || !self.entries().iter().any(|e| e.id == entry.id) {
            return;
        }
        if reviewed != held {
            entry.corrections.push(Correction {
                from: held.to_string(),
                to: reviewed.to_string(),
            });
        }
        entry.destination_app = app.clone();
        entry.insert_ok = true;
        if self.append(&entry).is_err() {
            return;
        }
        if let Some(app) = app {
            self.count(|metrics| {
                *metrics.app_successes.entry(app).or_insert(0) += 1;
            });
        }
    }

    pub fn insert_failed(&self, enabled: bool, failure: InsertFailure) {
        if !enabled {
            return;
        }
        self.count(|metrics| {
            *metrics
                .insert_failures
                .entry(failure.as_str().to_string())
                .or_insert(0) += 1;
        });
    }

    /// Deletes every dictation, counter and the derived profile. Works while
    /// recording is off.
    pub fn reset(&self) -> io::Result<()> {
        for path in [self.log_path(), self.metrics_path()] {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
        self.forget_profile();
        Ok(())
    }

    /// The personalization profile never outlives the permission to keep the
    /// history it was built from.
    pub fn forget_profile(&self) {
        let _ = fs::remove_file(self.profile_path());
    }

    fn append(&self, entry: &Entry) -> io::Result<()> {
        fs::create_dir_all(&self.folder)?;
        let path = self.log_path();
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut file = opts.open(&path)?;
        #[cfg(unix)]
        {
            let mut perms = file.metadata()?.permissions();
            perms.set_mode(0o600);
            let _ = fs::set_permissions(&path, perms);
        }
        let value = serde_json::to_value(entry)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut line = serde_json::to_vec(&value)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        line.push(b'\n');
        file.write_all(&line)
    }

    fn count(&self, change: impl FnOnce(&mut Metrics)) {
        let mut metrics = self.metrics();
        change(&mut metrics);
        let Ok(_) = fs::create_dir_all(&self.folder) else {
            return;
        };
        let Ok(data) = serde_json::to_vec(&metrics) else {
            return;
        };
        let path = self.metrics_path();
        if atomic_write(&path, &data).is_ok() {
            set_private(&path);
        }
    }
}

/// One dictation in memory. It becomes history only if it completes.
pub struct DictationLog {
    pub language: String,
    pub model_version: String,
    pub destination_app: Option<String>,
    failure: Option<InsertFailure>,
    draft: Option<String>,
    utterances: Vec<String>,
    drafts: i32,
    finals: i32,
    stopped: Option<Instant>,
}

impl DictationLog {
    pub fn new(language: impl Into<String>, model_version: impl Into<String>) -> Self {
        Self {
            language: language.into(),
            model_version: model_version.into(),
            destination_app: None,
            failure: None,
            draft: None,
            utterances: Vec::new(),
            drafts: 0,
            finals: 0,
            stopped: None,
        }
    }

    pub fn reading(&mut self, text: &str, final_utt: bool) {
        if final_utt {
            self.finals += 1;
            self.utterances
                .push(self.draft.clone().unwrap_or_else(|| text.to_string()));
            self.draft = None;
        } else {
            self.drafts += 1;
            self.draft = Some(text.to_string());
        }
    }

    pub fn failed(&mut self, reason: InsertFailure) {
        if self.failure.is_none() {
            self.failure = Some(reason);
        }
    }

    pub fn stop(&mut self) {
        self.stopped = Some(Instant::now());
    }

    pub fn save(&self, history: &History, enabled: bool, text: &str, held: bool) -> Entry {
        let latency = self
            .stopped
            .map(|t| t.elapsed().as_millis().min(i32::MAX as u128) as i32)
            .unwrap_or(0);
        let draft_text = self
            .utterances
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        let entry = Entry {
            id: new_id(),
            ts: now_iso8601(),
            language: self.language.clone(),
            model_version: self.model_version.clone(),
            draft_text,
            final_text: text.to_string(),
            corrections: Vec::new(),
            destination_app: self.destination_app.clone(),
            latency_ms: latency,
            insert_ok: !held,
        };
        history.record(enabled, entry.clone(), self.drafts, self.finals, self.failure);
        entry
    }
}

pub fn atomic_write(path: &Path, data: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    {
        let mut file = File::create(&tmp)?;
        file.write_all(data)?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn set_private(path: &Path) {
    #[cfg(unix)]
    {
        if let Ok(meta) = fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o600);
            let _ = fs::set_permissions(path, perms);
        }
    }
    let _ = path;
}

fn new_id() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO);
    let n = now.as_nanos();
    let pid = u128::from(std::process::id());
    let x = n ^ (pid << 96);
    format!(
        "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
        (x >> 96) as u32,
        (x >> 80) as u16,
        (x >> 64) as u16 & 0x0fff,
        (x >> 48) as u16 & 0x0fff,
        x & 0x0000_ffff_ffff_ffff
    )
}

pub(crate) fn now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    unix_to_iso8601(secs)
}

fn unix_to_iso8601(secs: u64) -> String {
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Howard Hinnant's civil-from-days, Unix epoch = 1970-01-01.
fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_history() -> (PathBuf, History) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "comilla-history-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        (dir.clone(), History::new(dir))
    }

    fn dictation(_history: &History, app: Option<&str>) -> DictationLog {
        let mut log = DictationLog::new("en", "en-default@test");
        log.destination_app = app.map(str::to_string);
        log.reading("hello word", false);
        log.reading("hello world", true);
        log
    }

    #[test]
    fn off_by_default_writes_nothing() {
        let (dir, history) = temp_history();
        let entry = dictation(&history, Some("com.example.editor")).save(
            &history,
            false,
            "hello world",
            false,
        );
        history.inserted(false, entry, "a", "b", Some("com.example.editor".into()));
        history.insert_failed(false, InsertFailure::Rejected);
        assert!(!dir.join(JSONL).exists());
        assert!(!dir.join(METRICS).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn writes_and_reads_back() {
        let (dir, history) = temp_history();
        let mut log = dictation(&history, Some("com.example.editor"));
        log.stop();
        std::thread::sleep(Duration::from_millis(20));
        log.save(&history, true, "hello world", false);

        let entry = history.entries().into_iter().next().unwrap();
        assert_eq!(entry.draft_text, "hello word");
        assert_eq!(entry.final_text, "hello world");
        assert!(entry.latency_ms >= 20);
        assert!(entry.insert_ok && entry.corrections.is_empty());
        assert_eq!(
            history.metrics(),
            Metrics {
                dictations: 1,
                drafts: 1,
                finals: 1,
                insert_failures: BTreeMap::new(),
                app_successes: BTreeMap::from([("com.example.editor".into(), 1)]),
            }
        );

        let line = fs::read_to_string(dir.join(JSONL)).unwrap();
        for key in [
            "id",
            "ts",
            "language",
            "model_version",
            "draft_text",
            "final_text",
            "corrections",
            "destination_app",
            "latency_ms",
            "insert_ok",
        ] {
            assert!(line.contains(&format!("\"{key}\":")), "{key} missing in {line}");
        }
        #[cfg(unix)]
        {
            let mode = fs::metadata(dir.join(JSONL)).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn later_insertion_appends_and_keeps_the_edit() {
        let (dir, history) = temp_history();
        let mut log = dictation(&history, None);
        log.failed(InsertFailure::NoField);
        log.failed(InsertFailure::Rejected);
        let entry = log.save(&history, true, "hello world", true);
        history.insert_failed(true, InsertFailure::Rejected);
        history.inserted(
            true,
            entry,
            "hello world",
            "hello, world",
            Some("com.example.chat".into()),
        );

        assert_eq!(history.entries().len(), 1);
        let saved = history.entries().into_iter().next().unwrap();
        assert!(saved.insert_ok);
        assert_eq!(saved.destination_app.as_deref(), Some("com.example.chat"));
        assert_eq!(
            saved.corrections,
            vec![Correction {
                from: "hello world".into(),
                to: "hello, world".into(),
            }]
        );
        assert_eq!(
            history.metrics().insert_failures,
            BTreeMap::from([("no_field".into(), 1), ("rejected".into(), 1)])
        );
        assert_eq!(
            history.metrics().app_successes,
            BTreeMap::from([("com.example.chat".into(), 1)])
        );
        let text = fs::read_to_string(dir.join(JSONL)).unwrap();
        assert_eq!(text.trim().lines().count(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reset_deletes_everything_even_when_off() {
        let (dir, history) = temp_history();
        let entry = dictation(&history, Some("com.example.editor")).save(
            &history,
            true,
            "hello world",
            true,
        );
        history.reset().unwrap();
        history.reset().unwrap();
        assert!(history.entries().is_empty());
        assert_eq!(history.metrics(), Metrics::default());

        history.inserted(true, entry, "hello world", "hello world", None);
        assert!(history.entries().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn civil_from_unix_epoch() {
        assert_eq!(unix_to_iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(unix_to_iso8601(1_703_246_400), "2023-12-22T12:00:00Z");
    }
}
