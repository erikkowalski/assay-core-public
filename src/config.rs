//! Reads the JSON configuration file that names the models Assay may use.

use crate::workspace::{ResourceId, stable_lookup_path};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The whole configuration file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Where audit records are appended, one JSON object per line.
    pub audit_log: PathBuf,
    /// Model entries by the name used on the command line (`--model local`).
    pub models: BTreeMap<String, ModelEntry>,
    /// The file this configuration was read from (Task 9, Slice 3B-1 Round 1): its path and the
    /// identity of the very descriptor its text was read through. Never part of the JSON (a
    /// `"source"` key is an unknown field and refused); `None` for a configuration that was
    /// not loaded by `Config::load`, which then cannot be used to protect a file read.
    #[serde(skip)]
    pub(crate) source: Option<ConfigSource>,
}

/// Where a configuration was loaded from: the stable lookup path it was opened by (the path
/// given, made absolute against the working directory at that moment if it was relative; see
/// `workspace::stable_lookup_path`) and the device and inode of the file that was opened and
/// read (not of whatever the path names later).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSource {
    path: PathBuf,
    id: ResourceId,
}

impl ConfigSource {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn id(&self) -> ResourceId {
        self.id
    }
}

/// One model endpoint. Any server with an OpenAI-compatible
/// `/v1/chat/completions` streaming endpoint works; nothing here is specific to Ollama.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    /// `IP:port`, for example `127.0.0.1:11434`. Checked by the policy, not here.
    pub address: String,
    /// Request path on that server, for example `/v1/chat/completions`.
    pub path: String,
    /// Model identifier sent in the request body, for example `llama3.2`.
    pub model: String,
}

#[derive(Debug)]
pub enum ConfigError {
    Read(PathBuf, std::io::Error),
    Parse(PathBuf, serde_json::Error),
    Invalid(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(path, error) => write!(f, "cannot read config {}: {error}", path.display()),
            Self::Parse(path, error) => write!(f, "invalid config {}: {error}", path.display()),
            Self::Invalid(message) => write!(f, "invalid config: {message}"),
        }
    }
}

impl Config {
    /// Reads, parses and checks the file at `path`. The file is opened once, by its stable
    /// lookup path (Round 2: a relative path is made absolute now, so a later change of working
    /// directory does not change which file `source` names); its identity is taken from that
    /// open descriptor (`fstat`) and its text is read through the same one, so `source` names
    /// the file whose text this is. If the identity or the lookup path cannot be had (`fstat`
    /// failing on an open file, or the working directory unreadable), loading still succeeds, as
    /// before, with `source` empty: `run`, `compare` and the other agent modes do not need it,
    /// and a file read refuses without it. Messages name `path` as it was given.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let read_error = |error| ConfigError::Read(path.to_path_buf(), error);
        let lookup = stable_lookup_path(path);
        let mut file =
            std::fs::File::open(lookup.as_deref().unwrap_or(path)).map_err(read_error)?;
        let id = file
            .metadata()
            .ok()
            .map(|metadata| ResourceId::of_open_file(&metadata));
        let mut text = String::new();
        file.read_to_string(&mut text).map_err(read_error)?;
        drop(file);
        let mut config: Config = serde_json::from_str(&text)
            .map_err(|error| ConfigError::Parse(path.to_path_buf(), error))?;
        config.validate()?;
        config.source = lookup.zip(id).map(|(path, id)| ConfigSource { path, id });
        Ok(config)
    }

    /// The file this configuration was loaded from, if `Config::load` made it.
    pub fn source(&self) -> Option<&ConfigSource> {
        self.source.as_ref()
    }

    /// Shape checks only. Whether an address may be contacted is the policy's job.
    fn validate(&self) -> Result<(), ConfigError> {
        for (name, entry) in &self.models {
            if !entry.path.starts_with('/') {
                return Err(ConfigError::Invalid(format!(
                    "model {name:?}: path must start with '/'"
                )));
            }
            if entry.model.is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "model {name:?}: model is empty"
                )));
            }
        }
        Ok(())
    }
}
