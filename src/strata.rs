//! The second engine: Strata, run through its own server program without its desktop app.
//!
//! Strata's setup prepares a model once and leaves a run config for it. The launcher takes that config as a profile,
//! puts its own settings in and starts the server the way it starts llama-server.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value as Json, json};

use crate::catalog::Model;
use crate::llama::app_dirs;
use crate::params::Values;

/// Runs with Strata's own Python: finds out what the model is and lets Strata's setup prepare it.
const PREPARE: &str = include_str!("strata_prepare.py");

#[derive(Debug, Clone)]
pub struct Strata {
    pub root: PathBuf,
    pub version: String,
    /// Where Strata's setup writes the run configs.
    configs: PathBuf,
}

/// A model that Strata has prepared: its run config.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile(Map<String, Json>);

fn state_folder() -> Option<PathBuf> {
    let home = env::home_dir()?;
    let base = |name: &str| env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    Some(if cfg!(windows) {
        base("LOCALAPPDATA").unwrap_or(home.join("AppData/Local")).join("Strata")
    } else {
        base("XDG_DATA_HOME").unwrap_or(home.join(".local/share")).join("strata")
    })
}

impl Strata {
    /// Strata next to the app, else where its installer puts it.
    pub fn find() -> Option<Self> {
        let state = state_folder()?;
        let configs = state.join("install");
        let mut places: Vec<PathBuf> = app_dirs().iter().map(|d| d.join("strata")).collect();
        places.push(state);
        places.iter().find_map(|p| Self::open(&p.join("terminal/current"), &configs))
    }

    pub fn open(root: &Path, configs: &Path) -> Option<Self> {
        let version = fs::read_to_string(root.join("VERSION")).ok()?;
        let strata = Strata { root: root.components().collect(), version: version.trim().into(), configs: configs.into() };
        (strata.python().is_file() && root.join("serve/server.py").is_file()).then_some(strata)
    }

    pub fn python(&self) -> PathBuf {
        self.root.join(if cfg!(windows) { r"python\python.exe" } else { "python/bin/python3" })
    }

    /// The newest run config that uses this model's files.
    pub fn profile(&self, model: &Model) -> Option<Profile> {
        let files = fs::read_dir(&self.configs).ok()?.flatten().filter(|f| {
            let name = f.file_name().to_string_lossy().to_lowercase();
            name.starts_with("strata-") && name.ends_with(".json")
        });
        let mut found: Vec<_> = files
            .filter_map(|f| {
                let config = serde_json::from_slice::<Map<String, Json>>(&fs::read(f.path()).ok()?).ok()?;
                let profile = Profile(config);
                profile.uses(model).then_some((f.metadata().ok()?.modified().ok()?, profile))
            })
            .collect();
        found.sort_by_key(|(time, _)| *time);
        found.pop().map(|(_, profile)| profile)
    }

    /// Arguments for Strata's Python that start the server with a config written by `run_config`.
    pub fn server_args(&self, config: &Path, v: &Values) -> Vec<String> {
        let script = self.root.join("serve/server.py").components().collect::<PathBuf>();
        let host = if v.on("lan") { "0.0.0.0" } else { "127.0.0.1" };
        let port = v.int("port").to_string();
        let (script, config) = (script.to_string_lossy(), config.to_string_lossy());
        ["-X", "utf8", &script, "--engine", "strata", "--config", &config, "--host", host, "--port", &port, "--parallel", "1"]
            .map(String::from)
            .into()
    }

    /// Arguments for Strata's Python that prepare a model.
    pub fn prepare_args(&self, model: &Model) -> Vec<String> {
        let draft = if model.has_mtp { "mtp" } else { "" };
        ["-X", "utf8", "-u", "-c", PREPARE, &self.root.to_string_lossy(), &model.id(), &self.configs.to_string_lossy(), draft]
            .map(String::from)
            .into()
    }
}

/// "Name-00001-of-00004.gguf" and its sisters are one model; Windows paths differ in case and slashes.
fn same_model(a: &str, b: &str) -> bool {
    let plain = |path: &str| {
        let path = if cfg!(windows) { path.to_lowercase().replace('/', "\\") } else { path.to_string() };
        crate::catalog::without_shard(&path)
    };
    plain(a) == plain(b)
}

impl Profile {
    pub fn new(config: Json) -> Option<Self> {
        match config {
            Json::Object(map) => Some(Profile(map)),
            _ => None,
        }
    }

    fn args(&self) -> Vec<String> {
        let list = self.0.get("args").and_then(Json::as_array);
        list.into_iter().flatten().filter_map(Json::as_str).map(String::from).collect()
    }

    fn uses(&self, model: &Model) -> bool {
        self.args().iter().any(|a| same_model(a, &model.id()))
    }

    fn arg(&self, flag: &str) -> Option<String> {
        let args = self.args();
        let at = args.iter().position(|a| a == flag)?;
        args.get(at + 1).cloned()
    }

    fn is_qwen4(&self) -> bool {
        self.0.get("arch").and_then(Json::as_str).is_some_and(|a| a.starts_with("qwen4exp"))
    }

    /// The prepared draft layer. Setup leaves it out of Qwen4's config, so it is looked up next to the model's trunk.
    fn draft_layer(&self) -> Option<String> {
        let whole = |folder: &Path| folder.join("dense.bin").is_file() && folder.join("draft_vocab.bin").is_file();
        let named = self.0.get("qwen4_mtp").and_then(Json::as_str).map(String::from).or(self.arg("--mtp"));
        if let Some(folder) = named.filter(|f| whole(Path::new(f))) {
            return Some(folder);
        }
        let trunk = PathBuf::from(self.arg("--native").filter(|_| self.is_qwen4())?);
        let near = ["mtp-rt-blk40", "mtp-rt"].map(|name| trunk.with_file_name(name));
        near.iter().find(|f| whole(f)).map(|f| f.to_string_lossy().into_owned())
    }

    pub fn has_draft_layer(&self) -> bool {
        self.draft_layer().is_some()
    }

    /// How far ahead the draft layer looks; Strata's own choice for models that were not measured.
    pub fn draft_depth(&self) -> i64 {
        let own = self.arg("--spec").and_then(|n| n.parse().ok()).unwrap_or(3);
        if self.is_qwen4() { 3 } else { own }
    }

    /// The config for one start. It holds the access key, so it belongs next to the key file.
    pub fn run_config(&self, strata: &Strata, model: &Model, v: &Values, key: &str, log: &Path) -> Result<Json, String> {
        let ctx = v.int("ctx");
        if model.context > 0 && ctx > model.context {
            return Err(format!("Strata: контекст этой модели не больше {} токенов.", model.context));
        }
        let mut args = Args(self.args());
        for flag in ["--rope-scaling", "--rope-scale", "--mtp", "--spec-min-p"] {
            args.remove(flag, 1);
        }
        args.remove("--vision", 0);
        args.set("--max-context", ctx);
        args.set("--kv-resident", ctx.min(32768));
        args.set("--vram-reserve-mib", v.int("reserve"));
        args.set(
            "--kv",
            match v.text("kv_type_k") {
                "f16" => "fp16",
                "q4_0" => "q4_0",
                _ => "int8",
            },
        );

        let mut config = self.0.clone();
        // Strata's own bookkeeping, and what the launcher decides itself
        config.retain(|key, _| {
            !key.starts_with("ui_")
                && !key.starts_with("qwen4_mtp")
                && !key.starts_with("args_")
                && !["state_epoch", "user_args", "vision", "thinking", "effort", "reasoning_effort", "sampling"]
                    .contains(&key.as_str())
        });
        let draft = self.draft_layer().filter(|_| v.on("mtp"));
        config.insert("mtp".into(), draft.is_some().into());
        if let Some(folder) = draft {
            args.set("--spec", v.int("mtp_depth").max(2)); // the engine refuses less
            if self.is_qwen4() {
                config.insert("qwen4_mtp".into(), folder.into());
                config.insert("qwen4_mtp_mode".into(), "on".into());
                config.insert("qwen4_mtp_spec".into(), v.int("mtp_depth").max(2).into());
            } else {
                args.set("--mtp", folder);
                if let Some(p) = self.arg("--spec-min-p") {
                    args.set("--spec-min-p", p);
                }
            }
        }
        let effort = match (v.text("reasoning"), v.text("effort")) {
            ("off", _) => "none",
            ("on", "") => "high",
            (_, effort) => effort,
        };
        if !effort.is_empty() {
            config.insert("reasoning_effort".into(), effort.into());
        }
        let number = |key: &str| v.get(key).map_or(Json::Null, |v| json!(v));
        config.insert(
            "sampling".into(),
            json!({
                "temperature": number("temp"), "top_p": number("top_p"), "top_k": number("top_k"), "min_p": number("min_p"),
                "presence_penalty": number("presence"), "repetition_penalty": number("repeat"),
            }),
        );
        config.insert("args".into(), args.0.into());
        config.insert("cwd".into(), strata.root.to_string_lossy().into());
        config.insert("log".into(), log.to_string_lossy().into());
        // Strata tells builds of a model apart by its own name, so the client's name goes into the aliases
        config.insert("aliases".into(), json!([v.text("alias")]));
        config.insert("api_key".into(), key.into());
        config.insert("port".into(), v.int("port").into());
        config.insert("open_browser".into(), false.into());
        Ok(Json::Object(config))
    }
}

struct Args(Vec<String>);

impl Args {
    fn remove(&mut self, flag: &str, values: usize) {
        while let Some(at) = self.0.iter().position(|a| a == flag) {
            self.0.drain(at..(at + 1 + values).min(self.0.len()));
        }
    }

    fn set(&mut self, flag: &str, value: impl ToString) {
        let value = value.to_string();
        match self.0.iter().position(|a| a == flag) {
            Some(at) if at + 1 < self.0.len() => self.0[at + 1] = value,
            _ => self.0.extend([flag.into(), value]),
        }
    }
}
