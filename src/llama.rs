//! Locates llama-server and asks it what hardware and options it knows.

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};
use std::{env, thread};

use regex_lite::Regex;
use sysinfo::System;

pub const EXE: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };

static DEVICE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*([A-Za-z]+\d+): (.+) \((\d+) MiB, (\d+) MiB free\)\s*$").unwrap());
static AMD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bAMD\b|Radeon|\bgfx\d").unwrap());
static IGPU: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)Radeon(?:\(TM\)|™)?(?: RX)?(?: Vega \d+)?(?: \d{3}M)?(?: Graphics)?(?: \(.*\))?$|RAPHAEL|GRANITE_RIDGE|PHOENIX|STRIX|REMBRANDT|RENOIR|CEZANNE",
    )
    .unwrap()
});
static ARC_CARD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bArc\b.*\b[AB]\d{3}\b").unwrap());
static OPTION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:^|\s)(--?[A-Za-z][\w-]*)").unwrap());
static BUILD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"build (\d+)|^(\d+) \(").unwrap());

#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    /// What --device expects, e.g. "Vulkan0".
    pub id: String,
    pub name: String,
    pub total_mib: u64,
}

impl Device {
    pub fn is_amd(&self) -> bool {
        AMD.is_match(&self.name)
    }

    /// Integrated GPUs report shared system RAM as their own, so memory size alone would pick the wrong one.
    pub fn is_integrated(&self) -> bool {
        IGPU.is_match(&self.name) || (self.name.contains("Intel") && !ARC_CARD.is_match(&self.name))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Machine {
    pub ram: u64,
    /// Physical cores.
    pub cores: i64,
}

impl Machine {
    pub fn detect() -> Self {
        let ram = System::new().map_or(0, |mut system| {
            system.refresh_memory();
            system.total_memory()
        });
        let logical = || thread::available_parallelism().map_or(4, |n| n.get());
        Machine { ram, cores: System::physical_core_count().unwrap_or_else(|_| logical()) as i64 }
    }
}

pub fn parse_devices(text: &str) -> Vec<Device> {
    text.lines()
        .filter_map(|line| DEVICE.captures(line))
        .map(|m| Device { id: m[1].into(), name: m[2].trim().into(), total_mib: m[3].parse().unwrap_or(0) })
        .collect()
}

/// Discrete before integrated, AMD before others, then the most memory.
pub fn best_device(devices: &[Device]) -> Option<&Device> {
    devices.iter().max_by_key(|d| (!d.is_integrated(), d.is_amd(), d.total_mib))
}

/// Every option named at the start of a --help entry.
pub fn parse_flags(help: &str) -> HashSet<String> {
    let mut flags = HashSet::new();
    for line in help.lines().filter(|l| l.starts_with('-') && !l.starts_with("-----")) {
        // "-fa,   --flash-attn [on|off]    description": the options end at the first wide gap not after a comma
        let mut end = line.len();
        let mut from = 0;
        while let Some(at) = line[from..].find("  ").map(|i| i + from) {
            if !line[..at].ends_with(',') {
                end = at;
                break;
            }
            from = at + line[at..].len() - line[at..].trim_start().len();
        }
        flags.extend(OPTION.captures_iter(&line[..end]).map(|m| m[1].to_string()));
    }
    flags
}

/// Starts console programs without a console window on Windows.
pub fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

fn run(program: &Path, arg: &str) -> Result<String, String> {
    let mut child = hidden(Command::new(program).arg(arg))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let read = |mut pipe: Box<dyn Read + Send>| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        })
    };
    let out = read(Box::new(child.stdout.take().unwrap()));
    let err = read(Box::new(child.stderr.take().unwrap()));
    let deadline = Instant::now() + Duration::from_secs(30);
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("программа не ответила за 30 секунд".into());
        }
        thread::sleep(Duration::from_millis(10));
    }
    Ok(out.join().unwrap_or_default() + "\n" + &err.join().unwrap_or_default())
}

/// One llama-server executable and what it reported about itself.
#[derive(Debug, Clone, Default)]
pub struct Build {
    pub path: PathBuf,
    pub version: String,
    pub flags: HashSet<String>,
    pub devices: Vec<Device>,
}

impl Build {
    pub fn probe(path: &Path) -> Result<Self, String> {
        let flags = parse_flags(&run(path, "--help")?);
        if !flags.contains("--model") {
            return Err("это не llama-server: программа не показала ожидаемую справку".into());
        }
        let text = run(path, "--version")?;
        let version = text.lines().find_map(|l| l.strip_prefix("version: ")).unwrap_or("?").trim().to_string();
        Ok(Build { path: path.into(), version, flags, devices: parse_devices(&run(path, "--list-devices")?) })
    }

    pub fn short_version(&self) -> String {
        match BUILD.captures(&self.version).and_then(|m| m.get(1).or(m.get(2))) {
            Some(n) => format!("b{}", n.as_str()),
            None => self.version.chars().take(40).collect(),
        }
    }
}

pub(crate) fn app_dirs() -> Vec<PathBuf> {
    let exe = env::current_exe().unwrap_or_default();
    // up to four levels: the program may sit in target/release of a checkout
    exe.ancestors().skip(1).take(5).map(Path::to_path_buf).collect()
}

/// llama-server next to the app (or in a neighbouring bin folder), then on PATH.
pub fn find_binary() -> Option<PathBuf> {
    let mut places = Vec::new();
    for base in app_dirs() {
        places.push(base.clone());
        places.push(base.join("bin"));
        let mut inner: Vec<PathBuf> =
            base.join("bin").read_dir().into_iter().flatten().flatten().map(|e| e.path()).collect();
        inner.sort();
        places.extend(inner);
        places.push(base.join("llama.cpp"));
        places.push(base.join("llama.cpp/build/bin"));
    }
    places.extend(env::var_os("PATH").iter().flat_map(env::split_paths));
    places.into_iter().map(|p| p.join(EXE)).find(|p| p.is_file())
}

pub fn default_model_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = app_dirs().iter().map(|d| d.join("models")).collect();
    if let Some(home) = env::home_dir() {
        dirs.extend(["models", ".lmstudio/models", ".cache/huggingface/hub"].map(|p| home.join(p).components().collect()));
    }
    dirs.retain(|d| d.is_dir());
    dirs.dedup();
    dirs
}
