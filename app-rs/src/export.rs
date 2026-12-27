//! Writes the `Comilla Dataset` bundle: `manifest.json`, `entries.jsonl` and
//! `labels/train.csv`. The layout is the contract shared with
//! `Sources/Comilla/HistoryExport.swift` and `tools/vsr_data/export_history.py` (in the comilla-vsr repo).
//! Text pairs only, and nothing leaves the Mac.

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::history::{Entry, History, now_iso8601};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};

pub const SCHEMA_VERSION: u32 = 1;
pub const BUNDLE_FOLDER: &str = "Comilla Dataset";
const PROVENANCE_ID: &str =
    "User-captured pairs (B5/M4 flywheel + future consented video capture)";
const CHECKPOINT_LABEL: &str = "research-only";
const CROP_STATUS: &str = "no_crops";
const LABELS_CSV: &str = "labels/train.csv";
const LABELS_FORMAT: &str = "dataset,rel_path,input_length,token_id_str";
const NO_CROPS_NOTE: &str = "Crop pairs require a future opt-in video-capture feature that does not exist. History stores no video. Every row is flagged no_crops.";
const NOT_TRAINABLE: &str =
    "History stores no video, and uncorrected text is output of a research-only model.";

#[derive(Debug)]
pub enum ExportError {
    HistoryDisabled,
    DestinationExists,
    Io(io::Error),
}

impl ExportError {
    pub fn user_message(&self) -> String {
        match self {
            Self::HistoryDisabled => {
                "Turn on Record history first. Export copies stored text, so recording has to be on."
                    .into()
            }
            Self::DestinationExists => {
                "A Comilla Dataset folder is already in that location. Choose a different folder."
                    .into()
            }
            Self::Io(err) => err.to_string(),
        }
    }
}

impl From<io::Error> for ExportError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// What a finished export reports back to the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exported {
    pub entries: usize,
    pub path: PathBuf,
}

impl Exported {
    pub fn message(&self) -> String {
        let noun = if self.entries == 1 { "entry" } else { "entries" };
        format!(
            "Exported {} {noun} to {}.",
            self.entries,
            self.path.display()
        )
    }
}

/// Creates a new bundle inside `parent`. Refuses while history is off, even if a
/// log is left over from when it was on.
pub fn export_dataset(
    history: &History,
    record_enabled: bool,
    learn_enabled: bool,
    parent: &Path,
) -> Result<Exported, ExportError> {
    if !record_enabled {
        return Err(ExportError::HistoryDisabled);
    }
    let entries = history.entries();
    fs::create_dir_all(parent)?;
    let bundle = parent.join(BUNDLE_FOLDER);
    create_private_dir(&bundle).map_err(|err| match err.kind() {
        io::ErrorKind::AlreadyExists => ExportError::DestinationExists,
        _ => ExportError::Io(err),
    })?;
    if let Err(err) = write_bundle(&bundle, &entries, learn_enabled) {
        // This call made the folder, so removing it lets the user retry.
        let _ = fs::remove_dir_all(&bundle);
        return Err(err.into());
    }
    Ok(Exported {
        entries: entries.len(),
        path: bundle,
    })
}

fn write_bundle(bundle: &Path, entries: &[Entry], learn_enabled: bool) -> io::Result<()> {
    let mut lines = Vec::new();
    for entry in entries {
        serde_json::to_writer(&mut lines, &sorted(row(entry)))?;
        lines.push(b'\n');
    }
    let mut manifest = serde_json::to_vec_pretty(&sorted(manifest(entries, learn_enabled)))?;
    manifest.push(b'\n');

    create_private_dir(&bundle.join("labels"))?;
    write_private(&bundle.join("entries.jsonl"), &lines)?;
    write_private(&bundle.join(LABELS_CSV), b"")?;
    // Last, so that a bundle with a manifest is complete.
    write_private(&bundle.join("manifest.json"), &manifest)
}

fn manifest(entries: &[Entry], learn_enabled: bool) -> Value {
    let corrected = entries
        .iter()
        .filter(|e| corrected_text(e).is_some())
        .count();
    let stamps = || entries.iter().map(|e| e.ts.as_str());
    let date_range = match (stamps().min(), stamps().max()) {
        (Some(earliest), Some(latest)) => json!({"earliest": earliest, "latest": latest}),
        _ => Value::Null,
    };
    json!({
        "schema_version": SCHEMA_VERSION,
        "exported_at": now_iso8601(),
        "counts": {
            "entries": entries.len(),
            "corrected": corrected,
            "no_crops": entries.len(),
            "with_crops": 0,
        },
        "date_range": date_range,
        "consent": {
            "history_enabled": true,
            "learn_from_history": learn_enabled,
            "video_capture": false,
            "local_only": true,
        },
        "provenance": {
            "checkpoint_label": CHECKPOINT_LABEL,
            "trainable": false,
            "reason": NOT_TRAINABLE,
            "register_id": PROVENANCE_ID,
        },
        "crops": {
            "status": CROP_STATUS,
            "note": NO_CROPS_NOTE,
            "labels_csv": LABELS_CSV,
            "labels_format": LABELS_FORMAT,
            "labels_rows": 0,
        },
    })
}

fn row(entry: &Entry) -> Value {
    let corrected = corrected_text(entry);
    let label_source = if corrected.is_some() {
        "user_corrected"
    } else {
        "model_output"
    };
    let transcript = corrected.clone().unwrap_or_else(|| entry.final_text.clone());
    json!({
        "id": entry.id,
        "ts": entry.ts,
        "language": entry.language,
        "original": entry.final_text,
        "corrected": corrected,
        "latency_ms": entry.latency_ms,
        "duration_ms": null,
        "model_id": entry.model_version,
        "crop_status": CROP_STATUS,
        "label_source": label_source,
        "transcript": transcript,
        "video_path": null,
        "speaker_id": null,
        "split": null,
        "license": "user-owned",
        "provenance_id": PROVENANCE_ID,
        "missing_fields": ["video_path", "speaker_id", "split", "duration_ms"],
    })
}

/// The text after the user's edits, or `None` if they changed nothing.
fn corrected_text(entry: &Entry) -> Option<String> {
    let mut text = entry.final_text.clone();
    let mut changed = false;
    for c in &entry.corrections {
        if c.from.is_empty() || c.from == c.to {
            continue;
        }
        if let Some(at) = text.rfind(&c.from) {
            text.replace_range(at..at + c.from.len(), &c.to);
            changed = true;
        }
    }
    changed.then_some(text)
}

/// Sorted keys, as both other writers emit them. A dependency may turn on
/// serde_json's insertion order, so this does not rely on the default map.
fn sorted(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut pairs: Vec<_> = map.into_iter().collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(
                pairs
                    .into_iter()
                    .map(|(k, v)| (k, sorted(v)))
                    .collect::<Map<_, _>>(),
            )
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sorted).collect()),
        other => other,
    }
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(path)
}

fn write_private(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    opts.mode(0o600);
    opts.open(path)?.write_all(data)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::history::Correction;

    fn folder(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("comilla-export-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn entry(id: &str, ts: &str, language: &str, text: &str, fix: &[(&str, &str)]) -> Entry {
        Entry {
            id: id.into(),
            ts: ts.into(),
            language: language.into(),
            model_version: "en-default@test".into(),
            draft_text: text.into(),
            final_text: text.into(),
            corrections: fix
                .iter()
                .map(|(from, to)| Correction {
                    from: (*from).into(),
                    to: (*to).into(),
                })
                .collect(),
            destination_app: Some("com.example.editor".into()),
            latency_ms: 250,
            insert_ok: true,
        }
    }

    fn keys(value: &Value) -> BTreeSet<&str> {
        value.as_object().unwrap().keys().map(String::as_str).collect()
    }

    fn read_json(path: PathBuf) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn writes_the_versioned_bundle() {
        let dir = folder("bundle");
        let history = History::new(dir.join("support"));
        history.record(
            true,
            entry("A", "2026-12-22T12:00:00Z", "en", "hello word", &[("word", "world")]),
            1,
            1,
            None,
        );
        history.record(
            true,
            entry("B", "2026-12-21T08:00:00Z", "es", "adiós/hasta", &[]),
            1,
            1,
            None,
        );
        let out = dir.join("out");
        let exported = export_dataset(&history, true, true, &out).unwrap();
        let bundle = out.join("Comilla Dataset");
        assert_eq!(
            exported.message(),
            format!("Exported 2 entries to {}.", bundle.display())
        );

        let manifest = read_json(bundle.join("manifest.json"));
        assert_eq!(
            keys(&manifest),
            BTreeSet::from([
                "schema_version", "exported_at", "counts", "date_range", "consent",
                "provenance", "crops",
            ])
        );
        assert_eq!(manifest["schema_version"], 1);
        assert!(manifest["exported_at"].as_str().unwrap().ends_with('Z'));
        assert_eq!(
            manifest["counts"],
            json!({"entries": 2, "corrected": 1, "no_crops": 2, "with_crops": 0})
        );
        assert_eq!(
            manifest["date_range"],
            json!({"earliest": "2026-12-21T08:00:00Z", "latest": "2026-12-22T12:00:00Z"})
        );
        assert_eq!(
            manifest["consent"],
            json!({"history_enabled": true, "learn_from_history": true,
                   "video_capture": false, "local_only": true})
        );
        assert_eq!(
            keys(&manifest["provenance"]),
            BTreeSet::from(["checkpoint_label", "trainable", "reason", "register_id"])
        );
        assert_eq!(manifest["provenance"]["checkpoint_label"], "research-only");
        assert_eq!(manifest["provenance"]["trainable"], false);
        assert_eq!(
            keys(&manifest["crops"]),
            BTreeSet::from(["status", "note", "labels_csv", "labels_format", "labels_rows"])
        );
        assert_eq!(manifest["crops"]["status"], "no_crops");
        assert_eq!(manifest["crops"]["labels_rows"], 0);

        let text = fs::read_to_string(bundle.join("entries.jsonl")).unwrap();
        assert!(text.ends_with('\n'));
        assert!(text.starts_with("{\"corrected\":\"hello world\",\"crop_status\":"));
        let rows: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            keys(&rows[0]),
            BTreeSet::from([
                "id", "ts", "language", "original", "corrected", "latency_ms", "duration_ms",
                "model_id", "crop_status", "label_source", "transcript", "video_path",
                "speaker_id", "split", "license", "provenance_id", "missing_fields",
            ])
        );
        assert_eq!(rows[0]["original"], "hello word");
        assert_eq!(rows[0]["transcript"], "hello world");
        assert_eq!(rows[0]["label_source"], "user_corrected");
        assert_eq!(rows[0]["model_id"], "en-default@test");
        assert!(rows[0]["duration_ms"].is_null() && rows[0]["video_path"].is_null());
        assert!(rows[1]["corrected"].is_null());
        assert_eq!(rows[1]["transcript"], "adiós/hasta");
        assert_eq!(rows[1]["label_source"], "model_output");
        assert_eq!(fs::read(bundle.join("labels/train.csv")).unwrap(), b"");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &str| fs::metadata(bundle.join(p)).unwrap().permissions().mode() & 0o777;
            for file in ["manifest.json", "entries.jsonl", "labels/train.csv"] {
                assert_eq!(mode(file), 0o600, "{file}");
            }
            assert_eq!(mode(""), 0o700);
            assert_eq!(mode("labels"), 0o700);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_history_still_writes_the_bundle() {
        let dir = folder("empty");
        let history = History::new(dir.join("support"));
        let exported = export_dataset(&history, true, false, &dir).unwrap();
        assert!(exported.message().starts_with("Exported 0 entries to "));
        let manifest = read_json(exported.path.join("manifest.json"));
        assert_eq!(manifest["counts"]["entries"], 0);
        assert!(manifest.as_object().unwrap().contains_key("date_range"));
        assert!(manifest["date_range"].is_null());
        assert_eq!(fs::read(exported.path.join("entries.jsonl")).unwrap(), b"");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_when_history_is_off_even_with_a_leftover_log() {
        let dir = folder("off");
        let history = History::new(dir.join("support"));
        history.record(true, entry("A", "2026-12-22T12:00:00Z", "en", "hi", &[]), 1, 1, None);
        let out = dir.join("out");
        let err = export_dataset(&history, false, false, &out).unwrap_err();
        assert!(matches!(err, ExportError::HistoryDisabled));
        assert!(err.user_message().contains("Record history"));
        assert!(!out.exists());
        assert!(!history.entries().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_existing_destination_is_left_alone() {
        let dir = folder("exists");
        let history = History::new(dir.join("support"));
        history.record(true, entry("A", "2026-12-22T12:00:00Z", "en", "hi", &[]), 1, 1, None);
        let first = export_dataset(&history, true, false, &dir).unwrap();
        assert!(first.message().starts_with("Exported 1 entry to "));
        let before = fs::read(first.path.join("manifest.json")).unwrap();
        let err = export_dataset(&history, true, false, &dir).unwrap_err();
        assert!(matches!(err, ExportError::DestinationExists));
        assert!(err.user_message().contains("already"));
        assert_eq!(fs::read(first.path.join("manifest.json")).unwrap(), before);
        let _ = fs::remove_dir_all(&dir);
    }
}
