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
    /// The ONNX files the real recognizer needs. When set, it alone decides what is installed.
    onnx: Option<OnnxModels>,
}

impl ModelFiles {
    pub fn new(support: &Path) -> Self {
        let comilla = support.join("Comilla");
        Self {
            shared: vec![comilla.join("Models").join("english-v1")],
            stub: Some(comilla.join("gpui-shell-stub-models")),
            onnx: None,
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
            onnx: None,
        }
    }

    /// Token table from the ONNX pack, if one is wired.
    pub fn token_table(&self) -> Vec<String> {
        self.onnx
            .as_ref()
            .map(OnnxModels::token_table)
            .unwrap_or_default()
    }

    /// Lookup for the real recognizer. Only English has been exported to ONNX.
    pub fn onnx(models: OnnxModels) -> Self {
        Self {
            shared: Vec::new(),
            stub: None,
            onnx: Some(models),
        }
    }

    /// The model setup screen to show when nothing is installed.
    pub fn setup(&self) -> ModelSetup {
        ModelSetup {
            manual: self.onnx.as_ref().map(|models| {
                format!(
                    "Copy the research-only ONNX files ({}) into {}. See app-rs/README.md.",
                    models.required().join(", "),
                    models.dir.display()
                )
            }),
            ..ModelSetup::default()
        }
    }

    /// Languages with both a non-empty vocabulary and weights, as `Language.installed(in:)`.
    pub fn languages(&self) -> Vec<Language> {
        if let Some(models) = &self.onnx {
            return match models.check() {
                Ok(()) => vec![Language::English],
                Err(_) => Vec::new(),
            };
        }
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

/// How the real recognizer scores a window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DecodeMode {
    #[default]
    Greedy,
    /// CTC-only beam. Worse than greedy on the one labelled clip (`docs/decisions.md`, M1.4).
    Beam,
    /// Attention decoder plus CTC, the `Engine/main.cpp` rule.
    Hybrid,
}

impl DecodeMode {
    /// `COMILLA_DECODE=greedy|beam|hybrid`.
    pub fn from_env() -> Self {
        match std::env::var("COMILLA_DECODE").as_deref() {
            Ok("beam") => Self::Beam,
            Ok("hybrid") => Self::Hybrid,
            _ => Self::Greedy,
        }
    }
}

/// The exported ONNX files. MediaPipe's two models are built into `crates/capture`.
#[derive(Debug, Clone)]
pub struct OnnxModels {
    pub dir: PathBuf,
    pub mode: DecodeMode,
}

impl OnnxModels {
    /// `COMILLA_MODEL_DIR`, else `Comilla/Models/onnx-en-v1` in Application Support.
    pub fn load_default() -> Self {
        let dir = std::env::var_os("COMILLA_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                dirs::data_dir()
                    .unwrap_or_default()
                    .join("Comilla/Models/onnx-en-v1")
            });
        Self {
            dir,
            mode: DecodeMode::from_env(),
        }
    }

    /// Hybrid needs the encoder graph that also emits `memory`.
    pub fn encoder(&self) -> PathBuf {
        let with_memory = self.dir.join("encoder_ctc.int8.with_memory.onnx");
        if self.mode == DecodeMode::Hybrid || with_memory.is_file() {
            with_memory
        } else {
            self.dir.join("encoder_ctc.int8.onnx")
        }
    }

    pub fn tokens(&self) -> PathBuf {
        self.dir.join("tokens.json")
    }

    pub fn decoder_step(&self) -> PathBuf {
        self.dir.join("decoder_step.onnx")
    }

    /// Token table the personalization bonus is indexed against. Empty when
    /// the files are missing so decode stays stock.
    pub fn token_table(&self) -> Vec<String> {
        crate::personalization::load_tokens(&self.tokens()).unwrap_or_default()
    }

    fn required(&self) -> Vec<&'static str> {
        if self.mode == DecodeMode::Hybrid {
            vec![
                "encoder_ctc.int8.with_memory.onnx",
                "tokens.json",
                "decoder_step.onnx",
            ]
        } else {
            vec!["encoder_ctc.int8.onnx", "tokens.json"]
        }
    }

    pub fn check(&self) -> Result<(), String> {
        let mut files = vec![self.encoder(), self.tokens()];
        if self.mode == DecodeMode::Hybrid {
            files.push(self.decoder_step());
        }
        for file in files {
            if !fs::metadata(&file).is_ok_and(|m| m.is_file() && m.len() > 0) {
                return Err(format!("Missing model file {}", file.display()));
            }
        }
        Ok(())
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
    /// Set when the files have to be copied in by hand; says which and where.
    pub manual: Option<String>,
}

impl ModelSetup {
    pub fn title(&self) -> &'static str {
        self.stage.map_or("Set up English", DownloadStage::title)
    }

    pub fn detail(&self) -> &str {
        if let Some(manual) = &self.manual {
            manual
        } else if let Some(error) = &self.error {
            error
        } else if self.stage.is_none() {
            "One click downloads and installs the lip-reading model. You’ll need 3 GB free. Then you can work offline."
        } else {
            "Comilla will open the next step automatically. Your camera stays off during setup."
        }
    }

    pub fn action_title(&self) -> &'static str {
        if self.manual.is_some() {
            "Check again"
        } else if self.stage.is_some() {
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

#[cfg(test)]
mod onnx_tests {
    use super::*;

    #[test]
    fn onnx_files_decide_what_is_installed() {
        let dir = std::env::temp_dir().join(format!("comilla-onnx-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut onnx = OnnxModels {
            dir: dir.clone(),
            mode: DecodeMode::Greedy,
        };
        let models = ModelFiles::onnx(onnx.clone());
        assert!(models.languages().is_empty());
        assert_eq!(models.setup().action_title(), "Check again");
        fs::write(onnx.encoder(), "x").unwrap();
        fs::write(onnx.tokens(), "x").unwrap();
        assert_eq!(models.languages(), [Language::English]);

        onnx.mode = DecodeMode::Hybrid;
        assert!(onnx.check().unwrap_err().contains("with_memory"));
        fs::remove_dir_all(dir).unwrap();
    }
}
