//! Runs a server (llama-server or Strata's) and watches it. Preparing a model for Strata is watched the same way.
//!
//! The server writes to a log file instead of a pipe, so it can outlive this program. running.json remembers it, and
//! the next start of the launcher picks it up again.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use regex_lite::Regex;
use serde::{Deserialize, Serialize};
use sysinfo::{Pid, Process, ProcessRefreshKind, ProcessesToUpdate, Signal, System};

use crate::config::write_atomic;
use crate::llama::hidden;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum State {
    #[default]
    Stopped,
    Starting,
    Running,
    Stopping,
}

/// A started server, as stored in running.json.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub pid: u32,
    /// Process start time: tells our server from an unrelated process that got the same pid later.
    pub started: u64,
    pub port: u16,
    /// Path of the model file.
    pub model: String,
    pub name: String,
    #[serde(default)]
    pub engine: Engine,
}

impl Run {
    /// Not a server: a model is being prepared for Strata.
    pub fn is_job(&self) -> bool {
        self.port == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Engine {
    #[default]
    Llama,
    Strata,
}

/// What to start.
pub struct Launch {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub folder: Option<PathBuf>,
    /// 0 for a job that is not a server.
    pub port: u16,
    pub engine: Engine,
}

#[derive(Default)]
struct Shared {
    state: State,
    run: Option<Run>,
    stop: bool,
    fresh_lines: Vec<String>,
    tail: Vec<String>,
    prompt_speed: f64,
    speed: f64,
    failure: Option<String>,
    done: bool,
}

/// What changed since the last look.
pub struct Update {
    pub state: State,
    pub run: Option<Run>,
    pub lines: Vec<String>,
    /// Tokens per second of the last answer: reading the prompt, generating.
    pub speeds: (f64, f64),
    pub failure: Option<String>,
    /// A job has just ended well.
    pub done: bool,
}

type Notify = Arc<dyn Fn() + Send + Sync>;

pub struct Server {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    folder: PathBuf,
    notify: Notify,
}

fn lock(shared: &(Mutex<Shared>, Condvar)) -> MutexGuard<'_, Shared> {
    shared.0.lock().unwrap_or_else(|e| e.into_inner())
}

impl Server {
    /// `notify` is called from a background thread whenever `update` has something new.
    pub fn new(folder: PathBuf, notify: impl Fn() + Send + Sync + 'static) -> Self {
        Server { shared: Arc::default(), folder, notify: Arc::new(notify) }
    }

    pub fn log_path(&self) -> PathBuf {
        self.folder.join("server.log")
    }

    pub fn state(&self) -> State {
        lock(&self.shared).state
    }

    /// The server that is starting, running or stopping.
    pub fn current(&self) -> Option<Run> {
        lock(&self.shared).run.clone()
    }

    pub fn update(&self) -> Update {
        let mut s = lock(&self.shared);
        Update {
            state: s.state,
            run: s.run.clone(),
            lines: std::mem::take(&mut s.fresh_lines),
            speeds: (s.prompt_speed, s.speed),
            failure: s.failure.take(),
            done: std::mem::take(&mut s.done),
        }
    }

    pub fn start(&self, launch: &Launch, model: &str, name: &str) -> io::Result<()> {
        if self.state() != State::Stopped {
            return Ok(());
        }
        fs::create_dir_all(&self.folder)?;
        File::create(self.log_path())?;
        let log = File::options().append(true).open(self.log_path())?; // Strata's engine adds lines of its own
        let mut command = Command::new(&launch.program);
        command.args(&launch.args).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
        if launch.engine == Engine::Strata {
            command.env("PYTHONNOUSERSITE", "1").env_remove("PYTHONHOME").env_remove("PYTHONPATH");
        }
        if let Some(folder) = launch.folder.as_deref().or(launch.program.parent()).filter(|p| p.is_dir()) {
            command.current_dir(folder);
        }
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0); // Ctrl+C in the terminal is not for it
        let child = hidden(&mut command).spawn()?;
        let started = start_time(child.id()).unwrap_or(0);
        let run = Run { pid: child.id(), started, port: launch.port, model: model.into(), name: name.into(), engine: launch.engine };
        let _ = write_atomic(&self.folder.join("running.json"), &serde_json::to_string(&run)?);
        self.watch(run, Some(child), State::Starting);
        Ok(())
    }

    /// Picks up a server that an earlier launcher left running.
    pub fn attach(&self) -> bool {
        let file = self.folder.join("running.json");
        let Some(run) = fs::read(&file).ok().and_then(|b| serde_json::from_slice::<Run>(&b).ok()) else {
            return false;
        };
        if run.started == 0 || start_time(run.pid) != Some(run.started) {
            let _ = fs::remove_file(file);
            return false;
        }
        self.watch(run, None, State::Starting);
        true
    }

    pub fn stop(&self) {
        let mut s = lock(&self.shared);
        if matches!(s.state, State::Starting | State::Running) {
            s.state = State::Stopping;
            s.stop = true;
            self.shared.1.notify_all();
        }
        drop(s);
        (self.notify)();
    }

    /// Waits until the server is gone; false on timeout.
    pub fn wait_stopped(&self, limit: Duration) -> bool {
        let deadline = Instant::now() + limit;
        while self.state() != State::Stopped {
            if Instant::now() > deadline {
                return false;
            }
            thread::sleep(Duration::from_millis(20));
        }
        true
    }

    fn watch(&self, run: Run, child: Option<Child>, state: State) {
        *lock(&self.shared) = Shared { state, run: Some(run.clone()), ..Default::default() };
        (self.notify)();
        let watcher = Watcher {
            shared: self.shared.clone(),
            notify: self.notify.clone(),
            log: LogTail::open(&self.log_path(), child.is_none()),
            record: self.folder.join("running.json"),
            child,
            run,
        };
        thread::spawn(move || watcher.run());
    }
}

struct Watcher {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    notify: Notify,
    log: LogTail,
    record: PathBuf,
    child: Option<Child>,
    run: Run,
}

impl Watcher {
    fn run(mut self) {
        let mut stopping: Option<Instant> = None;
        let mut family = Vec::new();
        let code = loop {
            self.read_log();
            if let Some(code) = self.exited() {
                break code;
            }
            let mut s = lock(&self.shared);
            if s.state == State::Starting && !self.run.is_job() {
                drop(s);
                let healthy = healthy(self.run.port);
                s = lock(&self.shared);
                if healthy && s.state == State::Starting {
                    s.state = State::Running;
                    drop(s);
                    (self.notify)();
                    s = lock(&self.shared);
                }
            }
            if s.stop {
                drop(s);
                let since = *stopping.get_or_insert_with(|| {
                    family = end_process(self.run.pid, false);
                    Instant::now()
                });
                if since.elapsed() > Duration::from_secs(8) {
                    end_process(self.run.pid, true);
                }
                thread::sleep(Duration::from_millis(50));
            } else {
                let pause = Duration::from_millis(if s.state == State::Running { 500 } else { 200 });
                drop(self.shared.1.wait_timeout(s, pause));
            }
        };
        // Strata's engine needs seconds to give its memory back, and the next model needs that memory
        let limit = Instant::now() + Duration::from_secs(15);
        while family.iter().any(|(pid, started)| start_time(*pid) == Some(*started)) && Instant::now() < limit {
            thread::sleep(Duration::from_millis(50));
        }
        self.read_log();
        let _ = fs::remove_file(&self.record);
        let mut s = lock(&self.shared);
        if self.run.is_job() && matches!(code, Some(0) | None) {
            s.done = !s.stop;
        } else if !s.stop {
            let what = match (self.run.is_job(), self.run.engine, s.state) {
                (true, ..) => "Подготовка модели прервалась",
                (_, Engine::Llama, State::Starting) => "llama-server завершился при запуске",
                (_, Engine::Llama, _) => "llama-server завершился во время работы",
                (_, Engine::Strata, State::Starting) => "Strata завершилась при запуске",
                (_, Engine::Strata, _) => "Strata завершилась во время работы",
            };
            let code = code.map_or(String::new(), |c| format!(" (код {c})"));
            let reason = explain(&s.tail).unwrap_or_else(|| "Причина в журнале.".into());
            s.failure = Some(format!("{what}{code}. {}", reason.trim_start_matches("error: ")));
        }
        s.state = State::Stopped;
        s.run = None;
        drop(s);
        (self.notify)();
    }

    /// Some(exit code) once the process is gone.
    fn exited(&mut self) -> Option<Option<i32>> {
        match &mut self.child {
            Some(child) => match child.try_wait() {
                Ok(None) => None,
                Ok(Some(status)) => Some(status.code()),
                Err(_) => Some(None),
            },
            None => (start_time(self.run.pid) != Some(self.run.started)).then_some(None),
        }
    }

    fn read_log(&mut self) {
        let lines = self.log.read();
        if lines.is_empty() {
            return;
        }
        let mut s = lock(&self.shared);
        for line in lines {
            match parse_speed(&line) {
                Some((true, speed)) => s.prompt_speed = speed,
                Some((false, speed)) => s.speed = speed,
                None => {
                    if let Some(speeds) = parse_strata_speeds(&line) {
                        (s.prompt_speed, s.speed) = speeds;
                    }
                }
            }
            s.tail.push(line.clone());
            s.fresh_lines.push(line);
        }
        let extra = s.tail.len().saturating_sub(300);
        s.tail.drain(..extra);
        let extra = s.fresh_lines.len().saturating_sub(5000);
        s.fresh_lines.drain(..extra);
        drop(s);
        (self.notify)();
    }
}

/// Follows a growing text file.
struct LogTail {
    file: Option<File>,
    rest: Vec<u8>,
}

impl LogTail {
    fn open(path: &Path, only_end: bool) -> Self {
        let mut file = File::open(path).ok();
        if let Some(f) = file.as_mut().filter(|_| only_end) {
            let from = f.metadata().map_or(0, |m| m.len().saturating_sub(256 * 1024));
            let _ = f.seek(SeekFrom::Start(from));
        }
        LogTail { file, rest: Vec::new() }
    }

    fn read(&mut self) -> Vec<String> {
        let Some(file) = &mut self.file else { return vec![] };
        let _ = file.read_to_end(&mut self.rest);
        let Some(end) = self.rest.iter().rposition(|&b| b == b'\n') else { return vec![] };
        let whole: Vec<u8> = self.rest.drain(..=end).collect();
        // a progress line rewrites itself with \r: only its last state counts
        let last = |line: &str| line.trim_end().rsplit('\r').next().unwrap_or_default().to_string();
        String::from_utf8_lossy(&whole).lines().map(last).filter(|l| !l.is_empty()).collect()
    }
}

/// Looks at one process; None when it does not exist.
fn with_process<T>(pid: u32, look: impl FnOnce(&Process) -> T) -> Option<T> {
    let pid = Pid::from_u32(pid);
    let mut system = System::new().ok()?;
    system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), true, ProcessRefreshKind::nothing());
    system.process(pid).map(look)
}

fn start_time(pid: u32) -> Option<u64> {
    with_process(pid, Process::start_time)
}

/// Asks politely first where that is possible; a Windows console program without a window can only be ended.
/// Its child processes end with it: Strata's engine and the steps of a preparation are such.
/// Returns the pid and start time of each.
pub fn end_process(pid: u32, force: bool) -> Vec<(u32, u64)> {
    let Ok(mut system) = System::new() else { return vec![] };
    system.refresh_processes_specifics(ProcessesToUpdate::All, true, ProcessRefreshKind::nothing());
    let mut family: Vec<&Process> = system.process(Pid::from_u32(pid)).into_iter().collect();
    let mut next = 0;
    while let Some(parent) = family.get(next).copied() {
        // a pid can be reused, so a real child is not older than its parent
        family.extend(system.processes().values().filter(|p| {
            p.parent() == Some(parent.pid()) && p.start_time() >= parent.start_time() && p.thread_kind().is_none()
        }));
        next += 1;
    }
    for process in &family {
        if force || process.kill_with(Signal::Term).is_none() {
            process.kill();
        }
    }
    family.iter().map(|p| (p.pid().as_u32(), p.start_time())).collect()
}

fn healthy(port: u16) -> bool {
    let ask = || -> io::Result<bool> {
        let limit = Duration::from_millis(800);
        let mut stream = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), limit)?;
        stream.set_read_timeout(Some(limit))?;
        stream.set_write_timeout(Some(limit))?;
        stream.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")?;
        let mut head = [0; 12];
        stream.read_exact(&mut head)?;
        Ok(&head[9..] == b"200")
    };
    ask().unwrap_or(false)
}

pub fn port_busy(port: u16) -> bool {
    TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(500)).is_ok()
}

/// Pid and program name of whoever listens on the port.
pub fn port_owner(port: u16) -> Option<(u32, String)> {
    let process = listeners::get_process_by_port(port, listeners::Protocol::TCP).ok()?;
    Some((process.pid, process.name))
}

/// (is it the prompt?, tokens per second) from llama-server's timing lines.
pub fn parse_speed(line: &str) -> Option<(bool, f64)> {
    let (before, _) = line.split_once(" tokens per second")?;
    let (what, _) = line.split_once("eval time =")?;
    let speed = before.rsplit([',', ' ']).next()?.parse().ok()?;
    Some((what.trim_end().ends_with("prompt"), speed))
}

static STRATA_SPEED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^strata serve: prompt .* read in [\d.]+ ms \(([\d.]+) tok/s\), \d+ generated in [\d.]+ ms \(([\d.]+) tok/s\)").unwrap()
});

/// Tokens per second (reading the prompt, generating) from the line Strata's engine writes after an answer.
pub fn parse_strata_speeds(line: &str) -> Option<(f64, f64)> {
    let found = STRATA_SPEED.captures(line)?;
    Some((found[1].parse().ok()?, found[2].parse().ok()?))
}

/// (what the servers print, what to tell the user)
static HINTS: LazyLock<Vec<(Regex, &str)>> = LazyLock::new(|| {
    [
        ("(?i)unknown model architecture", "Эта версия llama.cpp не знает такую модель. Обнови llama.cpp."),
        ("(?i)not enough free disk space", "Не хватает места на диске для подготовленных файлов."),
        (
            "(?i)OutOfDeviceMemory|out of memory|failed to allocate|unable to allocate|Compute error",
            "Не хватило памяти. Увеличь резерв видеопамяти, уменьши контекст или закрой программы, занимающие видеокарту.",
        ),
        ("(?i)couldn't bind|address already in use", "Порт занят другой программой. Выбери другой порт."),
        (
            "(?i)error while handling argument|invalid argument|error parsing",
            "llama-server не принял один из параметров. Проверь «Свои аргументы».",
        ),
        ("(?i)no usable GPU|invalid device", "Выбранная видеокарта недоступна. Выбери другую в настройках."),
    ]
    .map(|(pattern, hint)| (Regex::new(pattern).unwrap(), hint))
    .into()
});
static ERROR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\berror\b|\bfailed\b|\bunable\b|exception").unwrap());

/// "0.00.166.350 E llama_init_from_model: ..." - the first such line is the cause, the later ones are its echo.
static LOGGED_ERROR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[\d.]+ E (.+)").unwrap());

/// A hint for a failed start, or the error line that tells the most.
pub fn explain(log: &[String]) -> Option<String> {
    let hint = HINTS.iter().find(|(pattern, _)| log.iter().any(|l| pattern.is_match(l)));
    if let Some((_, hint)) = hint {
        return Some(hint.to_string());
    }
    let first = log.iter().find_map(|l| Some(LOGGED_ERROR.captures(l)?.get(1)?.as_str()));
    let line = first.or_else(|| log.iter().rev().map(String::as_str).find(|l| ERROR.is_match(l)))?;
    Some(line.trim().chars().take(300).collect())
}
