//! Settings file and API key. Only what differs from the recommendation is stored per model.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::params::Values;

/// The file format is shared with the Python version of the launcher.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub binary: String,
    pub model_dirs: Vec<String>,
    /// Empty: api-key.txt next to settings.json.
    pub key_file: String,
    pub last_model: String,
    pub shared: Values,
    pub models: BTreeMap<String, Values>,
}

pub struct Config {
    pub folder: PathBuf,
    pub first_run: bool,
    pub settings: Settings,
}

pub fn default_folder() -> PathBuf {
    if let Some(folder) = std::env::var_os("LLM_SERVER_LAUNCHER_HOME") {
        return folder.into();
    }
    let home = std::env::home_dir().unwrap_or_default();
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map_or(home.join("AppData/Roaming"), PathBuf::from)
    } else if cfg!(target_os = "macos") {
        home.join("Library/Application Support")
    } else {
        std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()).map_or(home.join(".config"), PathBuf::from)
    };
    base.join("llm-server-launcher")
}

/// Replaces the file only after the new content is completely written. Only this user can read it on Linux.
pub fn write_atomic(path: &Path, text: &str) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    private_file(&tmp)?.write_all(text.as_bytes())?;
    fs::rename(tmp, path)
}

fn private_file(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)
}

impl Config {
    pub fn load(folder: PathBuf) -> Self {
        let file = folder.join("settings.json");
        let text = fs::read_to_string(&file);
        let first_run = text.as_ref().is_err_and(|e| e.kind() == io::ErrorKind::NotFound);
        let settings = match text.map(|t| serde_json::from_str(t.trim_start_matches('\u{feff}'))) {
            Ok(Ok(settings)) => settings,
            Err(_) if first_run => Settings::default(),
            _ => {
                // keep the unreadable file for the user instead of overwriting it on the next save
                let _ = fs::rename(&file, folder.join("settings.broken.json"));
                Settings::default()
            }
        };
        Config { folder, first_run, settings }
    }

    pub fn save(&self) -> io::Result<()> {
        fs::create_dir_all(&self.folder)?;
        write_atomic(&self.folder.join("settings.json"), &serde_json::to_string_pretty(&self.settings)?)
    }

    pub fn key_path(&self) -> PathBuf {
        match self.settings.key_file.as_str() {
            "" => self.folder.join("api-key.txt"),
            path => path.into(),
        }
    }

    /// The key clients must send; created on first use.
    pub fn api_key(&self) -> io::Result<String> {
        let path = self.key_path();
        match fs::read_to_string(&path) {
            Ok(text) => {
                let lines = text.trim_start_matches('\u{feff}').lines().map(str::trim);
                if let Some(key) = lines.into_iter().find(|l| !l.is_empty() && !l.starts_with('#')) {
                    return Ok(key.into());
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes).map_err(|e| io::Error::other(e.to_string()))?;
        let key: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        writeln!(private_file(&path)?, "{key}")?;
        Ok(key)
    }
}

/// This computer's address in the local network; None when offline. Sends no packets.
pub fn lan_address() -> Option<String> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?; // reserved test address: only selects the outgoing interface
    let ip = socket.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then(|| ip.to_string())
}

/// opencode.jsonc (OpenCode 2.x) for a client that uses this server.
pub fn opencode_config(base_url: &str, key: &str, alias: &str, name: &str, ctx: i64) -> String {
    let config = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "model": format!("local/{alias}"),
        "providers": { "local": {
            "name": "Local LLM",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": { "baseURL": base_url, "apiKey": key },
            "models": { alias: { "name": name, "limit": { "context": ctx, "output": (ctx / 2).min(16384) } } },
        } },
    });
    format!("{config:#}")
}
