//! Every setting the window shows, and how it becomes llama-server arguments. Strata's side is in strata.rs.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::catalog::Model;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Text(v.into())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::Text(v)
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Bool(v) => write!(f, "{v}"),
            Value::Int(v) => write!(f, "{v}"),
            Value::Float(v) => write!(f, "{v}"),
            Value::Text(v) => write!(f, "{v}"),
        }
    }
}

/// Setting key -> value.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Values(pub BTreeMap<String, Value>);

impl Values {
    pub fn set(&mut self, key: &str, value: impl Into<Value>) {
        self.0.insert(key.into(), value.into());
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }

    pub fn on(&self, key: &str) -> bool {
        matches!(self.get(key), Some(Value::Bool(true)))
    }

    pub fn int(&self, key: &str) -> i64 {
        match self.get(key) {
            Some(Value::Int(n)) => *n,
            _ => 0,
        }
    }

    pub fn text(&self, key: &str) -> &str {
        match self.get(key) {
            Some(Value::Text(s)) => s,
            _ => "",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Int { low: i64, high: i64, step: i64 },
    Float { low: f64, high: f64 },
    Choice(&'static [(&'static str, &'static str)]),
    Bool,
    Text,
    File,
}

#[derive(Debug, Clone, Copy)]
pub struct Param {
    pub key: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    pub kind: Kind,
    pub help: &'static str,
    /// "--flag value" options; empty when `build_args` handles the setting itself.
    pub flag: &'static str,
    /// One value for all models (network settings).
    pub shared: bool,
}

const MAIN: &str = "Основное";
const MEMORY: &str = "Видеокарта и память";
const SPEED: &str = "Скорость";
const SAMPLING: &str = "Генерация";
pub const NETWORK: &str = "Сеть";
pub const GROUPS: [&str; 5] = [MAIN, MEMORY, SPEED, SAMPLING, NETWORK];

const KV_TYPES: Kind = Kind::Choice(&[
    ("f16", "f16: точный"),
    ("q8_0", "q8_0: вдвое меньше памяти"),
    ("q4_0", "q4_0: вчетверо меньше, хуже точность"),
]);

const fn p(key: &'static str, label: &'static str, group: &'static str, kind: Kind, flag: &'static str, help: &'static str) -> Param {
    Param { key, label, group, kind, help, flag, shared: false }
}

const fn int(low: i64, high: i64, step: i64) -> Kind {
    Kind::Int { low, high, step }
}

const fn float(low: f64, high: f64) -> Kind {
    Kind::Float { low, high }
}

pub const PARAMS: &[Param] = &[
    p("engine", "Движок", MAIN, Kind::Choice(&[(LLAMA, "llama.cpp"), (STRATA, "Strata")]), "",
      "Strata быстрее для MoE, которые не помещаются в видеопамять. Модель для неё один раз готовится и занимает место на диске."),
    p("ctx", "Контекст, токенов", MAIN, int(1024, 2_097_152, 4096), "--ctx-size",
      "Сколько текста модель держит в памяти. Чем больше, тем больше видеопамяти нужно."),
    p("reasoning", "Размышления", MAIN,
      Kind::Choice(&[("", "Как задано в модели"), ("on", "Включены"), ("off", "Выключены")]), "--reasoning",
      "Думает ли модель перед ответом. Выключи для быстрых коротких ответов."),
    p("effort", "Глубина размышлений", MAIN,
      Kind::Choice(&[("", "Как задано в модели"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"), ("max", "max")]),
      "--reasoning-effort", "Какие уровни доступны, зависит от модели."),
    p("vision", "Понимать картинки", MAIN, Kind::Bool, "", "Загружает файл mmproj. Занимает около 1 ГБ видеопамяти."),
    p("mmproj", "Файл mmproj", MAIN, Kind::File, "", "Находится автоматически, если лежит рядом с моделью."),
    p("parallel", "Запросов одновременно", MAIN, int(1, 64, 1), "--parallel",
      "Контекст делится между запросами. Для одного человека хватает 1."),

    p("device", "Видеокарта", MEMORY, Kind::Choice(&[]), "--device",
      "Встроенная графика процессора видит всю RAM как свою, но работает намного медленнее."),
    p("placement", "Распределение по памяти", MEMORY,
      Kind::Choice(&[("auto", "Авто"), ("manual", "Вручную"), ("cache", "Кэш экспертов MoE")]), "",
      "Авто: заполняет видеопамять до резерва. Кэш: держит на карте самые нужные эксперты, быстрее для MoE чуть больше видеопамяти."),
    p("reserve", "Резерв видеопамяти, МБ", MEMORY, int(256, 65536, 256), "",
      "Сколько оставить свободным. Поставь около 4000, если рядом открыт Blender или игра."),
    p("gpu_layers", "Слоёв на видеокарте", MEMORY, int(0, 999, 1), "", "Для ручного режима. 999: все слои."),
    p("cpu_moe", "Слоёв с экспертами в RAM", MEMORY, int(0, 999, 1), "",
      "Для ручного режима и MoE-моделей. Чем меньше, тем больше видеопамяти занято."),
    p("kv_type_k", "Тип KV-кэша (K)", MEMORY, KV_TYPES, "--cache-type-k", ""),
    p("kv_type_v", "Тип KV-кэша (V)", MEMORY, KV_TYPES, "--cache-type-v", "Сжатый V работает только вместе с Flash Attention."),
    p("flash_attn", "Flash Attention", MEMORY,
      Kind::Choice(&[("", "Как решит llama.cpp"), ("on", "Включено"), ("off", "Выключено")]), "--flash-attn", "Быстрее и экономит память."),
    p("load_mode", "Загрузка модели", MEMORY,
      Kind::Choice(&[("", "Как решит llama.cpp"), ("none", "Целиком в RAM"), ("mmap", "mmap"), ("mlock", "mlock: запретить выгрузку"), ("dio", "DirectIO")]),
      "--load-mode", "В RAM быстрее, если памяти хватает. mmap читает с диска по мере надобности."),

    p("batch", "Batch", SPEED, int(32, 16384, 256), "--batch-size", "Логический размер пакета при чтении запроса."),
    p("ubatch", "Micro-batch", SPEED, int(32, 16384, 256), "--ubatch-size",
      "Сильно влияет на чтение длинных запросов, когда эксперты лежат в RAM."),
    p("threads", "Потоков CPU", SPEED, int(1, 512, 1), "--threads", "Обычно лучше всего число физических ядер."),
    p("mtp", "MTP-ускорение", SPEED, Kind::Bool, "", "Модель предсказывает несколько токенов за шаг. Нужна встроенная MTP-голова."),
    p("mtp_depth", "Глубина MTP", SPEED, int(1, 16, 1), "", "Unsloth советует 2."),

    p("temp", "Temperature", SAMPLING, float(0.0, 5.0), "--temp", "Выше: разнообразнее. Ниже: предсказуемее."),
    p("top_p", "Top-P", SAMPLING, float(0.0, 1.0), "--top-p", ""),
    p("top_k", "Top-K", SAMPLING, int(0, 1000, 1), "--top-k", "0: выключено."),
    p("min_p", "Min-P", SAMPLING, float(0.0, 1.0), "--min-p", "0: выключено."),
    p("presence", "Presence penalty", SAMPLING, float(-2.0, 2.0), "--presence-penalty", ""),
    p("repeat", "Repeat penalty", SAMPLING, float(0.5, 2.0), "--repeat-penalty", "1: выключено."),
    p("extra", "Свои аргументы", SAMPLING, Kind::Text, "",
      "Добавляются в конец команды и перекрывают всё выше. Пример: --cache-ram 16384"),

    Param { shared: true, ..p("lan", "Доступ из домашней сети", NETWORK, Kind::Bool, "", "Если выключить, сервер будет виден только этому компьютеру.") },
    Param { shared: true, ..p("port", "Порт", NETWORK, int(1024, 65535, 1), "--port", "") },
    p("alias", "Имя модели для API", NETWORK, Kind::Text, "--alias", "Его указывают в OpenCode и других клиентах."),
];

impl Param {
    /// The value if the form can show it; None for a hand-edited or outdated settings file.
    pub fn accept(&self, value: &Value) -> Option<Value> {
        match (self.kind, value) {
            (Kind::Int { low, high, .. }, Value::Int(n)) if (low..=high).contains(n) => Some(value.clone()),
            (Kind::Float { .. }, Value::Int(n)) => self.accept(&Value::Float(*n as f64)),
            (Kind::Float { low, high }, Value::Float(x)) if (low..=high).contains(x) => Some(value.clone()),
            (Kind::Bool, Value::Bool(_)) | (Kind::Text | Kind::File, Value::Text(_)) => Some(value.clone()),
            (Kind::Choice(list), Value::Text(s)) if list.is_empty() || list.iter().any(|c| c.0 == s) => Some(value.clone()),
            _ => None,
        }
    }
}

/// Values of the "engine" setting.
pub const LLAMA: &str = "llama";
pub const STRATA: &str = "strata";
/// What the launcher passes on to Strata; it decides the rest itself.
const STRATA_KEYS: &[&str] = &[
    "engine", "ctx", "reasoning", "effort", "reserve", "kv_type_k", "mtp", "mtp_depth", "temp", "top_p", "top_k", "min_p", "presence",
    "repeat", "lan", "port", "alias",
];

/// Whether the setting does anything for this model with the current values.
pub fn relevant(key: &str, model: &Model, v: &Values) -> bool {
    let strata = v.text("engine") == STRATA;
    if strata && !STRATA_KEYS.contains(&key) {
        return false;
    }
    let manual = v.text("placement") == "manual";
    match key {
        "vision" => !v.text("mmproj").is_empty(),
        "mtp" => strata || model.has_mtp,
        "mtp_depth" => (strata || model.has_mtp) && v.on("mtp"),
        "gpu_layers" => manual,
        "cpu_moe" => manual && model.is_moe(),
        "reserve" => strata || !manual,
        _ => true,
    }
}

pub struct CommandLine {
    /// Arguments without the program.
    pub args: Vec<String>,
    /// Options this llama.cpp build does not know; they were left out.
    pub unknown: Vec<String>,
}

struct Builder<'a> {
    flags: &'a HashSet<String>,
    out: CommandLine,
}

impl Builder<'_> {
    fn add(&mut self, flag: &str, values: &[&str]) {
        if self.flags.contains(flag) {
            self.out.args.push(flag.into());
            self.out.args.extend(values.iter().map(|v| v.to_string()));
        } else {
            self.out.unknown.push(flag.into());
        }
    }

    fn int(&mut self, flag: &str, value: i64) {
        self.add(flag, &[&value.to_string()]);
    }
}

pub fn build_args(model: &Model, v: &Values, flags: &HashSet<String>, key_file: &str) -> Result<CommandLine, String> {
    let extra = split_extra(v.text("extra"))?;
    let mut b = Builder { flags, out: CommandLine { args: vec!["--model".into(), model.id()], unknown: vec![] } };
    for param in PARAMS.iter().filter(|p| !p.flag.is_empty() && relevant(p.key, model, v)) {
        // an empty choice means "let llama.cpp decide"
        if let Some(text) = v.get(param.key).map(Value::to_string).filter(|t| !t.is_empty()) {
            b.add(param.flag, &[&text]);
        }
    }

    let placement = v.text("placement");
    if placement == "manual" {
        b.add("--fit", &["off"]);
        b.int("--gpu-layers", v.int("gpu_layers"));
        if model.is_moe() && v.int("cpu_moe") > 0 {
            b.int("--n-cpu-moe", v.int("cpu_moe"));
        }
        if model.has_engram {
            b.add("--override-tensor", &["per_layer_token_embd=CPU"]); // a lookup table: useless in VRAM
        }
    } else {
        // --fit refuses to run together with --override-tensor, so placement is left to it entirely
        if placement == "cache" && model.is_moe() {
            b.add("--moe-cache-fit", &[]);
        } else {
            b.add("--fit", &["on"]);
            b.int("--fit-ctx", v.int("ctx"));
        }
        b.int("--fit-target", v.int("reserve"));
    }
    if v.on("vision") && !v.text("mmproj").is_empty() {
        b.add("--mmproj", &[v.text("mmproj")]);
    }
    if model.has_mtp && v.on("mtp") {
        b.add("--spec-type", &["draft-mtp"]);
        b.int("--spec-draft-n-max", v.int("mtp_depth"));
    }
    b.add("--host", &[if v.on("lan") { "0.0.0.0" } else { "127.0.0.1" }]);
    b.add("--api-key-file", &[key_file]);
    b.add("--cors-origins", &["localhost"]); // other web pages in the browser cannot call the server
    if flags.contains("--log-colors") {
        b.add("--log-colors", &["off"]);
    }
    b.out.args.extend(extra);
    Ok(b.out)
}

/// Splits like a shell but keeps backslashes, so Windows paths survive.
pub fn split_extra(text: &str) -> Result<Vec<String>, String> {
    let (mut out, mut word, mut quote) = (Vec::new(), None::<String>, None);
    for c in text.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            None if c.is_whitespace() => out.extend(word.take()),
            _ => word.get_or_insert_default().push(c),
        }
    }
    if quote.is_some() {
        return Err("В «Своих аргументах» не закрыта кавычка".into());
    }
    out.extend(word);
    Ok(out)
}

/// One line to paste into a terminal: PowerShell on Windows, a POSIX shell elsewhere.
pub fn shell_line(program: &str, args: &[String]) -> String {
    let safe = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || "-_./:=+\\".contains(c));
    let quote = |s: &str| match (safe(s) && (cfg!(windows) || !s.contains('\\')), cfg!(windows)) {
        (true, _) => s.to_string(),
        (false, true) => format!("'{}'", s.replace('\'', "''")),
        (false, false) => format!("'{}'", s.replace('\'', r"'\''")),
    };
    let start = quote(program);
    let call = if cfg!(windows) && start.starts_with('\'') { "& " } else { "" }; // PowerShell runs a quoted path only after &
    std::iter::once(format!("{call}{start}")).chain(args.iter().map(|a| quote(a))).collect::<Vec<_>>().join(" ")
}
