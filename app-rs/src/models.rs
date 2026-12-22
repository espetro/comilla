//! Installed-model lookup and the first-run download state, after `Sources/Comilla/ModelFiles.swift`.
//!
//! The Swift app's model folders are only ever read. The stub download writes placeholder
//! files under a shell-owned folder, so it can never pose as real weights to the Swift app.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::store::Language;

pub const MODEL_TERMS_URL: &str =
    "https://github.com/IgnacioNavarro/comilla/blob/main/docs/models.md";

#[derive(Debug, Clone)]
pub struct ModelFiles {
    /// Folders the Swift app owns. Read only.
    shared: Vec<PathBuf>,
    /// Where the stub download installs. `None` pretends every model is present.
    stub: Option<PathBuf>,
}

impl ModelFiles {
    pub fn new(support: &Path) -> Self {
        let comilla = support.join("Comilla");
        Self {
            shared: vec![comilla.join("Models").join("english-v1")],
            stub: Some(comilla.join("gpui-shell-stub-models")),
        }
    }

    pub fn load_default() -> Self {
        dirs::data_dir().map_or_else(Self::preinstalled, |support| Self::new(&support))
    }

    /// Every language available without touching disk, for demos and tests.
    pub fn preinstalled() -> Self {
        Self {
            shared: Vec::new(),
            stub: None,
        }
    }

    /// Languages with both a non-empty vocabulary and weights, as `Language.installed(in:)`.
    pub fn languages(&self) -> Vec<Language> {
        let Some(stub) = &self.stub else {
            return Language::ALL.to_vec();
        };
        Language::ALL
            .into_iter()
            .filter(|language| {
                self.shared
                    .iter()
                    .chain([stub])
                    .any(|folder| installed(folder, *language))
            })
            .collect()
    }

    /// Publishes placeholder English files from a staging folder, so a partial install is
    /// never visible.
    pub fn install_stub(&self) -> io::Result<()> {
        let Some(folder) = &self.stub else {
            return Ok(());
        };
        let staging = folder.with_extension("staging");
        let _ = fs::remove_dir_all(&staging);
        fs::create_dir_all(&staging)?;
        for extension in ["txt", "safetensors"] {
            fs::write(
                staging.join(format!("{}.{extension}", Language::English.key())),
                "stub model placeholder, not real weights\n",
            )?;
        }
        let _ = fs::remove_dir_all(folder);
        fs::rename(&staging, folder)
    }
}

fn installed(folder: &Path, language: Language) -> bool {
    ["txt", "safetensors"].iter().all(|extension| {
        fs::metadata(folder.join(format!("{}.{extension}", language.key())))
            .is_ok_and(|file| file.is_file() && file.len() > 0)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadStage {
    Downloading,
    Checking,
    Preparing,
}

impl DownloadStage {
    pub fn title(self) -> &'static str {
        match self {
            Self::Downloading => "Downloading English…",
            Self::Checking => "Checking the download…",
            Self::Preparing => "Preparing English…",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFailure {
    Checksum,
    Unavailable,
    Conversion,
}

impl ModelFailure {
    pub fn message(self) -> &'static str {
        match self {
            Self::Checksum => {
                "The download failed its integrity check. Comilla discarded the files."
            }
            Self::Unavailable => {
                "The model host is unavailable. Check your connection and try again."
            }
            Self::Conversion => {
                "Comilla could not prepare English. Check that you have 3 GB free and try again."
            }
        }
    }
}

/// State behind the model setup screen.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelSetup {
    /// `None` while waiting for the user to start (or restart) the download.
    pub stage: Option<DownloadStage>,
    /// Out of 100.
    pub percent: u8,
    pub error: Option<String>,
}

impl ModelSetup {
    pub fn title(&self) -> &'static str {
        self.stage.map_or("Set up English", DownloadStage::title)
    }

    pub fn detail(&self) -> &str {
        if let Some(error) = &self.error {
            error
        } else if self.stage.is_none() {
            "One click downloads and installs the lip-reading model. You’ll need 3 GB free. Then you can work offline."
        } else {
            "Comilla will open the next step automatically. Your camera stays off during setup."
        }
    }

    pub fn action_title(&self) -> &'static str {
        if self.stage.is_some() {
            "Cancel download"
        } else if self.error.is_some() {
            "Try again"
        } else {
            "Download English · 1 GB"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_needs_both_files() {
        let dir = std::env::temp_dir().join(format!("comilla-models-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let files = ModelFiles::new(&dir);
        assert!(files.languages().is_empty());

        let shared = dir.join("Comilla/Models/english-v1");
        fs::create_dir_all(&shared).unwrap();
        fs::write(shared.join("en.txt"), "a").unwrap();
        fs::write(shared.join("en.safetensors"), "").unwrap();
        assert!(files.languages().is_empty());

        files.install_stub().unwrap();
        assert_eq!(files.languages(), vec![Language::English]);
        // The stub never writes into the Swift app's folder.
        assert_eq!(fs::read(shared.join("en.safetensors")).unwrap(), b"");
        let _ = fs::remove_dir_all(&dir);
    }
}
