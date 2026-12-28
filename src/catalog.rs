//! Finds GGUF models on disk and describes them.

use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex_lite::Regex;

use crate::gguf::{self, Value};

static SHARD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^(.+)-(\d{5})-of-(\d{5})\.gguf$").unwrap());
static SHARD_TAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"-\d{5}-of-\d{5}$").unwrap());
static QUANT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)").unwrap());
static DRAFT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^(mtp|dflash2?|draft|eagle3?)-").unwrap());

#[derive(Debug, Clone, Default)]
pub struct Model {
    pub path: PathBuf,
    pub name: String,
    pub quant: String,
    /// All shards together, bytes.
    pub size: u64,
    /// The part of `size` that never goes to the graphics card: token and n-gram embeddings.
    pub tables: u64,
    pub arch: String,
    pub layers: i64,
    pub context: i64,
    pub experts: i64,
    pub has_mtp: bool,
    /// The KV cache can be stored in quantized form (keys, values).
    pub quant_kv_k: bool,
    pub quant_kv_v: bool,
    pub has_engram: bool,
    pub temp: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub mmproj: Option<PathBuf>,
    /// Why it cannot be started; empty when it can.
    pub problem: String,
}

impl Model {
    pub fn is_moe(&self) -> bool {
        self.experts > 0
    }

    /// Settings key: the path as text.
    pub fn id(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }

    /// Model id for API clients, e.g. "Qwen3.8 Flash Next" -> "qwen3.8-flash-next".
    pub fn alias(&self) -> String {
        let mut out = String::new();
        for c in self.name.to_lowercase().chars() {
            if c.is_ascii_alphanumeric() || c == '.' {
                out.push(c);
            } else if !out.is_empty() && !out.ends_with('-') {
                out.push('-');
            }
        }
        let out = out.trim_end_matches('-');
        if out.is_empty() { "model".into() } else { out.into() }
    }
}

/// Where quant names stand in the text; they must be whole dash- or dot-separated words.
fn quants(text: &str) -> Vec<Range<usize>> {
    let edge = |c: Option<char>| matches!(c, None | Some('-' | '.' | '_'));
    QUANT
        .find_iter(text)
        .map(|m| m.range())
        .filter(|r| edge(text[..r.start].chars().next_back()) && edge(text[r.end..].chars().next()))
        .collect()
}

/// The path without "-00001-of-00004.gguf": the same for all files of a model.
pub(crate) fn without_shard(path: &str) -> String {
    match SHARD.captures(path) {
        Some(m) => m[1].into(),
        None => path.into(),
    }
}

fn stem(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    SHARD_TAIL.replace(&stem, "").into_owned()
}

fn quant_of(path: &Path, file_type: Option<i64>) -> String {
    let folder = path.parent().and_then(Path::file_name).unwrap_or_default().to_string_lossy();
    for text in [stem(path).as_str(), &folder] {
        if let Some(r) = quants(text).pop() {
            return text[r].to_uppercase();
        }
    }
    file_type.map(gguf::file_type_name).unwrap_or_default().into()
}

fn name_from_file(path: &Path) -> String {
    let full = stem(path);
    let mut name = full.clone();
    for r in quants(&full).into_iter().rev() {
        name.replace_range(r, "");
    }
    let name = name.trim_matches(['-', '.', ' ', '_']);
    if name.is_empty() { full } else { name.into() }
}

fn clean_name(raw: &str) -> String {
    let raw = raw.replace('_', " ");
    let mut words: Vec<&str> = raw.split_whitespace().collect();
    // some converters write "Qwen Qwen3.6 27B": drop the vendor when the next word repeats it
    if words.len() > 1 && words[1].to_lowercase().starts_with(&words[0].to_lowercase()) {
        words.remove(0);
    }
    words.join(" ")
}

fn is_gguf(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn lower_name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().to_lowercase()
}

/// Vision projector next to the model, or one level up (quants often sit in subfolders).
fn find_mmproj(folder: &Path, root: &Path) -> Option<PathBuf> {
    let parent = folder.parent().filter(|p| folder != root && p.starts_with(root));
    for dir in [Some(folder), parent].into_iter().flatten() {
        let mut found: Vec<PathBuf> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| is_gguf(p) && lower_name(p).contains("mmproj"))
            .collect();
        found.sort_by_key(|p| {
            let name = lower_name(p);
            let rank = ["bf16", "f16", "q8_0"].iter().position(|q| name.contains(q)).unwrap_or(9);
            (rank, name)
        });
        if !found.is_empty() {
            return Some(found.swap_remove(0));
        }
    }
    None
}

fn total_size<'a>(paths: impl IntoIterator<Item = &'a PathBuf>) -> u64 {
    paths.into_iter().filter_map(|p| fs::metadata(p).ok()).map(|m| m.len()).sum()
}

/// Reads one model. None for files that are not chat models (projectors, drafts).
fn describe(path: &Path, shards: &[PathBuf], root: &Path) -> Option<Model> {
    let mut model = Model {
        path: path.into(),
        name: name_from_file(path),
        quant: quant_of(path, None),
        size: total_size(shards),
        ..Default::default()
    };
    let meta = match gguf::read_metadata(path) {
        Ok(meta) => meta,
        Err(e) => {
            model.problem = format!("Файл не читается: {e}");
            return Some(model);
        }
    };
    let text = |key: &str| meta.get(key).and_then(Value::as_text).unwrap_or_default();
    let arch = text("general.architecture").to_string();
    if arch == "clip" || !matches!(text("general.type"), "" | "model") {
        return None;
    }
    let int = |key: &str| meta.get(&format!("{arch}.{key}")).and_then(Value::as_int).unwrap_or(0);
    let sampling = |key: &str| {
        let x = meta.get(&format!("general.sampling.{key}")).and_then(Value::as_float)?;
        Some((x * 1e4).round() / 1e4) // stored as f32: 0.949999988 -> 0.95
    };
    let name = clean_name(text("general.name"));
    if !name.is_empty() {
        model.name = name;
    }
    model.quant = quant_of(path, meta.get("general.file_type").and_then(Value::as_int));
    model.layers = int("block_count");
    model.context = int("context_length");
    model.experts = int("expert_count");
    // Quantized caches work in blocks of 32 values, and llama.cpp refuses heads of other sizes.
    let head = int("embedding_length") / int("attention.head_count").max(1);
    let blocks = |kind: &str| {
        let size = |key: String, fallback| Some(int(&key)).filter(|n| *n > 0).unwrap_or(fallback);
        let main = size(format!("attention.{kind}_length"), head);
        main % 32 == 0 && size(format!("attention.{kind}_length_swa"), main) % 32 == 0
    };
    model.quant_kv_k = blocks("key");
    model.quant_kv_v = blocks("value");
    model.has_mtp = int("nextn_predict_layers") > 0;
    model.has_engram = meta.contains_key(&format!("{arch}.ple.layers"));
    model.temp = sampling("temp");
    model.top_p = sampling("top_p");
    model.top_k = sampling("top_k").map(|x| x as i64);
    model.min_p = sampling("min_p");
    model.tables = shards.iter().filter_map(|p| gguf::table_bytes(p).ok()).sum();
    model.mmproj = find_mmproj(path.parent()?, root);
    model.arch = arch;
    Some(model)
}

fn walk(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let (path, Ok(kind)) = (entry.path(), entry.file_type()) else { continue };
        if kind.is_dir() {
            if entry.file_name() != ".cache" {
                walk(&path, found); // .cache holds half-downloaded Hugging Face files
            }
        } else if is_gguf(&path) {
            let name = lower_name(&path);
            if !name.contains("mmproj") && !name.starts_with("downloading_") && !DRAFT.is_match(&name) {
                found.push(path);
            }
        }
    }
}

/// All models in the folders, sorted by name. A model split into shards counts as one.
pub fn scan(folders: &[PathBuf]) -> Vec<Model> {
    let mut models: BTreeMap<PathBuf, Model> = BTreeMap::new();
    for root in folders {
        let mut files = Vec::new();
        walk(root, &mut files);
        let mut groups: BTreeMap<(PathBuf, String, usize), BTreeMap<usize, PathBuf>> = BTreeMap::new();
        for path in files {
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if path.with_file_name(format!("{name}.prepared.json")).exists() {
                continue; // Strata's working copy of a model
            }
            if let Some(m) = SHARD.captures(&name) {
                let (no, count) = (m[2].parse().unwrap_or(0), m[3].parse().unwrap_or(0));
                let folder = path.parent().unwrap_or(root).to_path_buf();
                groups.entry((folder, m[1].to_string(), count)).or_default().insert(no, path);
            } else if let Some(model) = describe(&path, std::slice::from_ref(&path), root) {
                models.insert(path, model);
            }
        }
        for ((_, _, count), parts) in groups {
            let paths: Vec<PathBuf> = parts.values().cloned().collect();
            let complete = (1..=count).all(|n| parts.contains_key(&n));
            let model = if complete && count > 0 {
                describe(&parts[&1], &paths, root)
            } else {
                Some(Model {
                    path: paths[0].clone(),
                    name: name_from_file(&paths[0]),
                    quant: quant_of(&paths[0], None),
                    size: total_size(&paths),
                    problem: format!("Скачаны не все части: {} из {count}", parts.len()),
                    ..Default::default()
                })
            };
            if let Some(model) = model {
                models.insert(model.path.clone(), model);
            }
        }
    }
    let mut models: Vec<Model> = models.into_values().collect();
    models.sort_by_key(|m| (m.name.to_lowercase(), m.size));
    models
}
