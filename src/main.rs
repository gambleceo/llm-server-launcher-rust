#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use llm_server_launcher::catalog::{self, Model};
use llm_server_launcher::config::{Config, default_folder, lan_address, opencode_config, write_atomic};
use llm_server_launcher::llama::{self, Build, Machine};
use llm_server_launcher::monitor::{self, History, Monitor, Sample};
use llm_server_launcher::params::{self, GROUPS, Kind, NETWORK, PARAMS, Param, STRATA, Value, Values, relevant};
use llm_server_launcher::recommend::{best_engine, for_strata, recommend};
use llm_server_launcher::server::{Engine, Launch, Run, Server, State, end_process, port_busy, port_owner};
use llm_server_launcher::strata::{Profile, Strata};
use slint::{CloseRequestResponse, ComponentHandle, Model as _, ModelRc, SharedString, Timer, TimerMode, VecModel};

slint::include_modules!();

const LOG_TAB: i32 = GROUPS.len() as i32;
const MONITOR_TAB: i32 = LOG_TAB + 1;
const LOG_LINES: usize = 3000;

thread_local! {
    static CONTROLLER: RefCell<Option<Rc<RefCell<Controller>>>> = const { RefCell::new(None) };
}

/// Runs on the window's thread. Never call it from inside itself, and never block in it on a system dialog.
fn with<R>(f: impl FnOnce(&mut Controller) -> R) -> Option<R> {
    let controller = CONTROLLER.with_borrow(|c| c.clone())?;
    let result = f(&mut controller.borrow_mut());
    Some(result)
}

fn on_ui_thread(f: impl FnOnce(&mut Controller) + Send + 'static) {
    let _ = slint::invoke_from_event_loop(move || {
        with(f);
    });
}

/// What the message on screen asks.
enum Question {
    Notice,
    StopOther { pid: u32 },
    Prepare,
    Close,
}

struct Found {
    build: Result<Build, String>,
    strata: Option<Strata>,
    models: Vec<Model>,
}

struct Controller {
    ui: MainWindow,
    config: Config,
    pc: Machine,
    build: Option<Build>,
    trouble: String,
    strata: Option<Strata>,
    /// The selected model as Strata has prepared it.
    profile: Option<Profile>,
    models: Vec<Model>,
    /// Indexes into `models` that match the search.
    shown: Vec<usize>,
    search: String,
    model: Option<Model>,
    values: Values,
    defaults: Values,
    rows: Rc<VecModel<ModelRow>>,
    fields: Rc<VecModel<Field>>,
    field_params: Vec<&'static Param>,
    /// One list per setting, so that refreshing a row does not rebuild an open combo box.
    choices: HashMap<&'static str, (Vec<String>, ModelRc<SharedString>)>,
    log: Rc<VecModel<SharedString>>,
    folders: Rc<VecModel<SharedString>>,
    server: Server,
    state: State,
    monitor: Monitor,
    history: History,
    meters: Rc<VecModel<MeterPair>>,
    question: Question,
    quitting: bool,
    unsaved: bool,
    save_timer: Timer,
    notice_timer: Timer,
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.1} ГБ", bytes as f64 / 1e9)
}

fn grouped(n: i64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

impl Controller {
    fn app(&self) -> App<'_> {
        self.ui.global::<App>()
    }

    // ---------------------------------------------------------------- models

    /// Looks at llama-server and the model folders again, in the background.
    fn reload(&mut self) {
        self.app().set_build("Поиск моделей…".into());
        let binary = self.config.settings.binary.clone();
        let folders: Vec<PathBuf> = self.config.settings.model_dirs.iter().map(PathBuf::from).collect();
        thread::spawn(move || {
            let build = match binary.as_str() {
                "" => Err("Укажи, где находится llama-server: кнопка «Папки…» слева.".into()),
                path => Build::probe(Path::new(path)).map_err(|e| format!("llama-server не отвечает: {e}")),
            };
            let models = catalog::scan(&folders);
            let strata = Strata::find();
            on_ui_thread(move |c| c.loaded(Found { build, strata, models }));
        });
    }

    fn loaded(&mut self, found: Found) {
        self.flush();
        (self.build, self.trouble) = match found.build {
            Ok(build) => (Some(build), String::new()),
            Err(trouble) => (None, trouble),
        };
        self.strata = found.strata;
        let llama = self.build.as_ref().map(|b| format!("llama.cpp {}", b.short_version()));
        let strata = self.strata.as_ref().map(|s| format!("Strata {}", s.version));
        self.app().set_build(llama.into_iter().chain(strata).collect::<Vec<_>>().join(", ").into());
        self.models = found.models;
        let wanted = self.model.as_ref().map_or(self.config.settings.last_model.clone(), Model::id);
        let pick = self.models.iter().position(|m| m.id() == wanted);
        let pick = pick.or_else(|| self.models.iter().position(|m| m.problem.is_empty()));
        self.show_model(pick);
    }

    fn list_models(&mut self) {
        let words: Vec<String> = self.search.to_lowercase().split_whitespace().map(str::to_string).collect();
        let running = self.server_model();
        let current = self.model.as_ref().map(Model::id);
        self.shown.clear();
        let mut rows = Vec::new();
        let mut selected = -1;
        for (i, m) in self.models.iter().enumerate() {
            let text = format!("{} {} {}", m.name, m.quant, m.id()).to_lowercase();
            if !words.iter().all(|w| text.contains(w)) {
                continue;
            }
            if current.as_deref() == Some(&m.id()) {
                selected = rows.len() as i32;
            }
            let detail = if m.problem.is_empty() {
                let parts = [m.quant.clone(), gigabytes(m.size), if m.is_moe() { "MoE".into() } else { String::new() }];
                parts.into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join("  ")
            } else {
                m.problem.clone()
            };
            rows.push(ModelRow {
                name: m.name.as_str().into(),
                detail: detail.into(),
                problem: !m.problem.is_empty(),
                running: running.as_deref() == Some(&m.id()),
            });
            self.shown.push(i);
        }
        if self.rows.iter().ne(rows.iter().cloned()) {
            self.rows.set_vec(rows);
        }
        self.app().set_current(selected);
    }

    fn server_model(&self) -> Option<String> {
        self.server.current().map(|r| r.model)
    }

    fn show_model(&mut self, index: Option<usize>) {
        self.flush();
        self.model = index.and_then(|i| self.models.get(i)).cloned();
        (self.values, self.defaults) = Default::default();
        self.profile = self.strata.as_ref().zip(self.model.as_ref()).and_then(|(s, m)| s.profile(m));
        if let Some(model) = self.model.as_ref().filter(|m| m.problem.is_empty()) {
            let id = model.id();
            let own = self.config.settings.models.get(&id);
            let engine = own.map_or("", |v| v.text("engine")).to_string();
            self.defaults = self.recommended(model, &engine);
            self.values = self.defaults.clone();
            let settings = &mut self.config.settings;
            settings.last_model = id;
            let own = settings.models.get(&settings.last_model);
            for (key, value) in settings.shared.0.iter().chain(own.iter().flat_map(|v| &v.0)) {
                if let Some(value) = PARAMS.iter().find(|p| p.key == key).and_then(|p| p.accept(value)) {
                    self.values.0.insert(key.clone(), value);
                }
            }
        }
        let (title, meta) = match &self.model {
            Some(m) => {
                let facts = [
                    m.quant.clone(),
                    gigabytes(m.size),
                    m.arch.clone(),
                    if m.layers > 0 { format!("слоёв: {}", m.layers) } else { String::new() },
                    if m.is_moe() { format!("MoE, экспертов: {}", m.experts) } else { String::new() },
                    if m.context > 0 { format!("контекст до {}", grouped(m.context)) } else { String::new() },
                ];
                (m.name.clone(), facts.into_iter().filter(|f| !f.is_empty()).collect::<Vec<_>>().join("   "))
            }
            None if self.models.is_empty() => {
                ("Моделей пока нет".into(), "Добавь папку с файлами GGUF: кнопка «Папки…» слева.".into())
            }
            None => ("Модель не выбрана".into(), "Выбери модель слева.".into()),
        };
        let app = self.app();
        app.set_title(title.into());
        app.set_meta(meta.into());
        app.set_usable(self.usable());
        self.list_models();
        self.open_tab(self.app().get_tab());
        self.refresh();
    }

    /// The recommendation for an engine; an empty name means the best one.
    fn recommended(&self, model: &Model, engine: &str) -> Values {
        let devices = self.build.as_ref().map_or(&[][..], |b| &b.devices);
        let mut values = recommend(model, devices, self.pc);
        let best = best_engine(model, devices, self.profile.as_ref());
        if self.strata.is_some() && (if engine.is_empty() { best } else { engine }) == STRATA {
            for_strata(&mut values, self.profile.as_ref());
        }
        values.set("engine", best);
        values
    }

    /// What was not changed by hand follows the recommendation for the new engine.
    fn follow_engine(&mut self) {
        let Some(model) = &self.model else { return };
        let defaults = self.recommended(model, self.values.text("engine"));
        for (key, value) in &defaults.0 {
            if key != "engine" && self.values.get(key) == self.defaults.get(key) {
                self.values.0.insert(key.clone(), value.clone());
            }
        }
        self.defaults = defaults;
    }

    fn uses_strata(&self) -> bool {
        self.values.text("engine") == STRATA
    }

    fn usable(&self) -> bool {
        !self.values.0.is_empty()
    }

    // ---------------------------------------------------------------- settings

    fn open_tab(&mut self, tab: i32) {
        self.app().set_tab(tab);
        let group = GROUPS.get(tab as usize).copied().unwrap_or_default();
        self.field_params = PARAMS.iter().filter(|p| self.usable() && p.group == group && self.offered(p)).collect();
        let fields: Vec<Field> = self.field_params.clone().into_iter().map(|p| self.field(p)).collect();
        self.fields.set_vec(fields);
        self.watch_load();
    }

    /// Without Strata there is no engine to choose.
    fn offered(&self, param: &Param) -> bool {
        param.key != "engine" || self.strata.is_some() || self.uses_strata()
    }

    fn options(&self, param: &Param) -> Vec<(String, String)> {
        let Kind::Choice(fixed) = param.kind else { return vec![] };
        let mut list: Vec<(String, String)> = fixed.iter().map(|(v, t)| (v.to_string(), t.to_string())).collect();
        if param.key == "device" {
            for d in self.build.iter().flat_map(|b| &b.devices) {
                let size = if d.is_integrated() { "встроенная".into() } else { format!("{:.0} ГБ", d.total_mib as f64 / 1024.0) };
                list.push((d.id.clone(), format!("{} ({}, {size})", d.name, d.id)));
            }
            list.push(("none".into(), "Без видеокарты, только процессор".into()));
        }
        let current = self.values.text(param.key);
        if !list.iter().any(|(v, _)| v == current) {
            list.push((current.into(), if current.is_empty() { "Не выбрана".into() } else { format!("{current} (недоступна)") }));
        }
        list
    }

    fn describe(&self, param: &Param, value: &Value) -> String {
        match value {
            Value::Bool(on) => if *on { "включено" } else { "выключено" }.into(),
            Value::Text(s) if s.is_empty() && param.kind == Kind::Text => "пусто".into(),
            Value::Text(s) => self.options(param).into_iter().find(|(v, _)| v == s).map_or(s.clone(), |(_, t)| t),
            _ => value.to_string(),
        }
    }

    fn field(&mut self, param: &'static Param) -> Field {
        let value = self.values.get(param.key).cloned().unwrap_or(Value::Bool(false));
        let default = self.defaults.get(param.key).cloned().unwrap_or(Value::Bool(false));
        let mut field = Field {
            key: param.key.into(),
            label: param.label.into(),
            help: param.help.into(),
            enabled: self.model.as_ref().is_some_and(|m| relevant(param.key, m, &self.values)),
            changed: value != default,
            recommended: self.describe(param, &default).into(),
            ..Default::default()
        };
        match (param.kind, &value) {
            (Kind::Int { low, high, step }, Value::Int(n)) => {
                field.kind = FieldKind::Number;
                (field.number, field.low, field.high, field.step) = (*n as i32, low as i32, high as i32, step as i32);
            }
            (Kind::Choice(_), Value::Text(current)) => {
                field.kind = FieldKind::Choice;
                let options = self.options(param);
                field.index = options.iter().position(|(v, _)| v == current).map_or(-1, |i| i as i32);
                let labels: Vec<String> = options.into_iter().map(|(_, text)| text).collect();
                let cached = self.choices.entry(param.key).or_default();
                if cached.0 != labels {
                    *cached = (labels.clone(), ModelRc::new(VecModel::from_iter(labels.iter().map(SharedString::from))));
                }
                field.choices = cached.1.clone();
            }
            (Kind::Bool, Value::Bool(on)) => {
                field.kind = FieldKind::Switch;
                field.checked = *on;
            }
            (kind, value) => {
                field.kind = if kind == Kind::File { FieldKind::File } else { FieldKind::Text };
                field.text = value.to_string().into();
            }
        }
        field
    }

    fn set(&mut self, key: &str, value: Value) {
        if self.values.get(key).is_none_or(|old| *old == value) {
            return;
        }
        self.values.0.insert(key.into(), value);
        if key == "engine" {
            self.follow_engine();
        }
        self.unsaved = true;
        self.save_timer.start(TimerMode::SingleShot, Duration::from_millis(500), || {
            with(Controller::flush);
        });
        self.refresh();
    }

    /// Text typed into a field. False when it is not a valid value; the previous one stays in force then.
    fn set_text(&mut self, key: &str, text: &str) -> bool {
        let Some(param) = PARAMS.iter().find(|p| p.key == key) else { return false };
        let value = match param.kind {
            Kind::Float { .. } => text.trim().replace(',', ".").parse().ok().map(Value::Float),
            _ => Some(Value::from(text)),
        };
        let Some(value) = value.and_then(|v| param.accept(&v)) else { return false };
        self.set(key, value);
        true
    }

    fn set_choice(&mut self, key: &str, index: i32) {
        let Some(param) = PARAMS.iter().find(|p| p.key == key) else { return };
        if let Some((value, _)) = self.options(param).into_iter().nth(index as usize) {
            self.set(key, value.into());
        }
    }

    fn reset(&mut self, key: &str) {
        if let Some(value) = self.defaults.get(key).cloned() {
            self.set(key, value);
        }
    }

    fn reset_all(&mut self) {
        for param in PARAMS.iter().filter(|p| !p.shared) {
            self.reset(param.key);
        }
    }

    /// Brings the window in line with the current values.
    fn refresh(&mut self) {
        for (i, param) in self.field_params.clone().into_iter().enumerate() {
            let field = self.field(param);
            if self.fields.row_data(i).as_ref() != Some(&field) {
                self.fields.set_row_data(i, field);
            }
        }
        let mut warning = if self.uses_strata() { String::new() } else { self.trouble.clone() };
        let mut command = String::new();
        if self.uses_strata() {
            match (&self.strata, &self.profile) {
                (None, _) => warning = "Strata не найдена. Положи её в папку strata рядом с приложением или выбери llama.cpp.".into(),
                (_, None) => warning = "Strata ещё не готовила эту модель. Подготовка начнётся по кнопке запуска.".into(),
                (Some(strata), _) => {
                    command = params::shell_line(&strata.python().to_string_lossy(), &strata.server_args(&self.strata_config(), &self.values));
                }
            }
        } else {
            match self.command_line() {
                Some(Ok(line)) => {
                    let program = self.build.as_ref().map_or(llama::EXE.into(), |b| b.path.to_string_lossy());
                    command = params::shell_line(&program, &line.args);
                    if !line.unknown.is_empty() && self.build.is_some() {
                        warning = format!("Эта версия llama.cpp не знает: {}", line.unknown.join(", "));
                    }
                }
                Some(Err(e)) => warning = e,
                None => {
                    if let Some(m) = self.model.as_ref().filter(|m| !m.problem.is_empty()) {
                        warning = m.problem.clone();
                    }
                }
            }
        }
        let app = self.app();
        app.set_warning(warning.into());
        app.set_command(command.into());
        app.set_address(format!("{}/v1", self.url()).into());
        self.show_state();
    }

    fn command_line(&self) -> Option<Result<params::CommandLine, String>> {
        let model = self.model.as_ref().filter(|_| self.usable())?;
        let empty = Default::default();
        let flags = self.build.as_ref().map_or(&empty, |b| &b.flags);
        Some(params::build_args(model, &self.values, flags, &self.config.key_path().to_string_lossy()))
    }

    fn strata_config(&self) -> PathBuf {
        self.config.folder.join("strata-run.json")
    }

    /// Writes the config for Strata's server and says how to start it.
    fn strata_launch(&self) -> Result<Launch, String> {
        let (Some(strata), Some(profile), Some(model)) = (&self.strata, &self.profile, &self.model) else {
            return Err("Strata не готова к запуску этой модели.".into());
        };
        let key = self.config.api_key().map_err(|e| format!("ключ доступа: {e}"))?;
        let config = profile.run_config(strata, model, &self.values, &key, &self.server.log_path())?;
        let file = self.strata_config();
        write_atomic(&file, &format!("{config:#}")).map_err(|e| format!("файл настроек Strata: {e}"))?;
        Ok(Launch {
            program: strata.python(),
            args: strata.server_args(&file, &self.values),
            folder: Some(strata.root.clone()),
            port: self.values.int("port") as u16,
            engine: Engine::Strata,
        })
    }

    fn llama_launch(&self) -> Option<Result<Launch, String>> {
        let (line, build) = (self.command_line()?, self.build.as_ref()?);
        // llama-server needs the key file to exist
        let line = line.and_then(|l| self.config.api_key().map(|_| l).map_err(|e| format!("ключ доступа: {e}")));
        Some(line.map(|line| Launch {
            program: build.path.clone(),
            args: line.args,
            folder: None,
            port: self.values.int("port") as u16,
            engine: Engine::Llama,
        }))
    }

    /// Writes pending changes. Only differences from the recommendation are stored.
    fn flush(&mut self) {
        self.save_timer.stop();
        if !std::mem::take(&mut self.unsaved) {
            return;
        }
        if let Some(model) = self.model.as_ref().filter(|_| self.usable()) {
            let (mut shared, mut own) = (Values::default(), Values::default());
            for param in PARAMS {
                let (value, default) = (self.values.get(param.key), self.defaults.get(param.key));
                if let Some(value) = value.filter(|_| value != default) {
                    let target = if param.shared { &mut shared } else { &mut own };
                    target.set(param.key, value.clone());
                }
            }
            self.config.settings.shared = shared;
            if own.0.is_empty() {
                self.config.settings.models.remove(&model.id());
            } else {
                self.config.settings.models.insert(model.id(), own);
            }
        }
        self.save();
    }

    fn save(&mut self) {
        if let Err(e) = self.config.save() {
            self.notice(&format!("Настройки не сохранились: {e}"));
        }
    }

    // ---------------------------------------------------------------- server

    fn toggle(&mut self) {
        match self.server.state() {
            State::Stopped => self.start(),
            State::Starting | State::Running => self.server.stop(),
            State::Stopping => {}
        }
    }

    fn start(&mut self) {
        self.flush();
        let port = self.values.int("port") as u16;
        if self.uses_strata() && self.profile.is_none() {
            return self.offer_preparation();
        }
        if port_busy(port) {
            return self.port_taken(port);
        }
        let launch = if self.uses_strata() { Some(self.strata_launch()) } else { self.llama_launch() };
        match launch {
            Some(Ok(launch)) => self.launch(&launch),
            Some(Err(e)) => self.tell(&format!("Запустить не получилось. {e}")),
            None => {}
        }
    }

    fn launch(&mut self, launch: &Launch) {
        let Some(model) = &self.model else { return };
        let result = self.server.start(launch, &model.id(), &model.name);
        self.log.clear();
        self.app().set_speed("".into());
        match result {
            Ok(()) => self.open_tab(LOG_TAB),
            Err(e) => self.tell(&format!("Программа {} не запустилась: {e}", launch.program.display())),
        }
    }

    fn offer_preparation(&mut self) {
        let Some(size) = self.model.as_ref().filter(|_| self.strata.is_some()).map(|m| gigabytes(m.size)) else { return };
        self.ask(
            Question::Prepare,
            &format!(
                "Strata должна один раз подготовить эту модель. Она запишет на диск свои файлы (не больше размера модели, {size}) \
                 и для некоторых моделей скачает MTP-слой, около 5 ГБ. Сами файлы GGUF не изменятся."
            ),
            &["Подготовить", "Отмена"],
        );
    }

    fn prepare(&mut self) {
        let (Some(strata), Some(model)) = (&self.strata, &self.model) else { return };
        let launch = Launch {
            program: strata.python(),
            args: strata.prepare_args(model),
            folder: Some(strata.root.clone()),
            port: 0,
            engine: Engine::Strata,
        };
        self.launch(&launch);
    }

    /// Offers to stop another llama-server on the port. Other programs are never touched.
    fn port_taken(&mut self, port: u16) {
        match port_owner(port) {
            Some((pid, name)) if name.to_lowercase().starts_with("llama-server") => self.ask(
                Question::StopOther { pid },
                &format!("На порту {port} уже работает другой llama-server (PID {pid}). Остановить его и запустить выбранную модель?"),
                &["Остановить и запустить", "Отмена"],
            ),
            owner => {
                let name = owner.map_or("с неизвестным именем".into(), |(_, name)| name);
                self.tell(&format!("Порт {port} занят программой {name}. Выбери другой порт на вкладке «{NETWORK}»."));
            }
        }
    }

    fn stop_other_and_start(&mut self, pid: u32) {
        let port = self.values.int("port") as u16;
        self.notice("Останавливаю другой сервер…");
        thread::spawn(move || {
            end_process(pid, false);
            let deadline = Instant::now() + Duration::from_secs(12);
            while port_busy(port) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(100));
            }
            on_ui_thread(move |c| {
                if port_busy(port) {
                    c.tell("Другой сервер не остановился. Попробуй закрыть его вручную.");
                } else {
                    c.start();
                }
            });
        });
    }

    /// Takes over what the server's watcher has collected.
    fn sync_server(&mut self) {
        let update = self.server.update();
        if !update.lines.is_empty() {
            self.log.extend(update.lines.into_iter().map(SharedString::from));
            let extra = self.log.row_count().saturating_sub(LOG_LINES);
            if extra > 0 {
                let kept: Vec<SharedString> = self.log.iter().skip(extra).collect();
                self.log.set_vec(kept);
            }
        }
        if update.speeds.1 > 0.0 {
            let (prompt, speed) = update.speeds;
            self.app().set_speed(format!("Последний ответ: {speed:.1} ток/с, чтение запроса {prompt:.0} ток/с").into());
        }
        if update.state != self.state {
            self.state = update.state;
            self.list_models();
        }
        self.show_state();
        self.watch_load();
        if self.quitting && self.state == State::Stopped {
            let _ = slint::quit_event_loop();
        } else if let Some(failure) = update.failure {
            self.open_tab(LOG_TAB);
            self.tell(&failure);
        } else if update.done {
            self.notice("Модель подготовлена, можно запускать");
            self.reload();
        }
    }

    fn show_state(&self) {
        let run = self.server.current();
        let job = run.as_ref().is_some_and(Run::is_job);
        let name = run.map_or(String::new(), |r| format!(": {}", r.name));
        let (state, text) = match self.state {
            State::Stopped => (ServerState::Stopped, "Остановлен".into()),
            State::Starting if job => (ServerState::Starting, format!("Готовится для Strata{name}")),
            State::Starting => (ServerState::Starting, format!("Загружается{name}")),
            State::Running => (ServerState::Running, format!("Работает{name}")),
            State::Stopping => (ServerState::Stopping, format!("Останавливается{name}")),
        };
        let app = self.app();
        app.set_state(state);
        app.set_state_text(text.into());
        app.set_can_start(match self.state {
            State::Stopped => self.usable() && if self.uses_strata() { self.strata.is_some() } else { self.build.is_some() },
            State::Stopping => false,
            _ => true,
        });
    }

    // ---------------------------------------------------------------- load of the computer

    /// Measures while someone looks, and while a model runs, so that the graphs already show how it loaded.
    fn watch_load(&mut self) {
        let open = self.app().get_tab() == MONITOR_TAB;
        self.monitor.set_wanted(open || self.state != State::Stopped);
        if open {
            self.show_load();
        }
    }

    fn measured(&mut self, sample: Option<Sample>) {
        self.history.push(sample);
        if self.app().get_tab() == MONITOR_TAB {
            self.show_load();
        }
    }

    fn show_load(&self) {
        let meters: Vec<Meter> = self.history.meters().into_iter().map(meter_view).collect();
        let pairs = meters.as_chunks::<2>().0.iter().cloned().map(|[left, right]| MeterPair { left, right });
        if pairs.len() == self.meters.row_count() {
            for (i, pair) in pairs.enumerate() {
                self.meters.set_row_data(i, pair);
            }
        } else {
            self.meters.set_vec(pairs.collect::<Vec<_>>());
        }
    }

    // ---------------------------------------------------------------- network

    fn url(&self) -> String {
        let lan = if self.values.on("lan") { lan_address() } else { None };
        format!("http://{}:{}", lan.unwrap_or("127.0.0.1".into()), self.values.int("port"))
    }

    fn copy(&mut self, text: &str, done: &str) {
        self.ui.invoke_copy_text(text.into());
        self.notice(done);
    }

    fn copy_with_key(&mut self, make: impl FnOnce(&Self, String) -> String, done: &str) {
        match self.config.api_key() {
            Ok(key) => {
                let text = make(self, key);
                self.copy(&text, done);
            }
            Err(e) => self.tell(&format!("Ключ доступа не прочитан: {e}")),
        }
    }

    fn copy_opencode(&mut self) {
        let Some(name) = self.model.as_ref().map(|m| m.name.clone()) else { return };
        self.copy_with_key(
            |c, key| opencode_config(&format!("{}/v1", c.url()), &key, c.values.text("alias"), &name, c.values.int("ctx")),
            "Конфиг OpenCode скопирован. В нём есть ключ доступа, не публикуй его",
        );
    }

    fn open_chat(&mut self) {
        let Some(run) = self.server.current().filter(|r| !r.is_job()) else { return };
        self.copy_with_key(|_, key| key, "Ключ скопирован: вставь его в настройках чата, поле API Key");
        if let Err(e) = open::that_detached(format!("http://127.0.0.1:{}", run.port)) {
            self.tell(&format!("Браузер не открылся: {e}"));
        }
    }

    // ---------------------------------------------------------------- messages

    fn notice(&mut self, text: &str) {
        self.app().set_notice(text.into());
        self.notice_timer.start(TimerMode::SingleShot, Duration::from_secs(6), || {
            with(|c| c.app().set_notice("".into()));
        });
    }

    fn tell(&mut self, text: &str) {
        self.ask(Question::Notice, text, &["Понятно"]);
    }

    fn ask(&mut self, question: Question, text: &str, answers: &[&str]) {
        self.question = question;
        let app = self.app();
        app.set_message(text.into());
        app.set_answers(ModelRc::new(VecModel::from_iter(answers.iter().map(|a| SharedString::from(*a)))));
        app.set_overlay(Overlay::Message);
    }

    fn answer(&mut self, index: i32) {
        self.app().set_overlay(Overlay::None);
        match (std::mem::replace(&mut self.question, Question::Notice), index) {
            (Question::StopOther { pid }, 0) => self.stop_other_and_start(pid),
            (Question::Prepare, 0) => self.prepare(),
            (Question::Close, 0) => {
                let _ = slint::quit_event_loop();
            }
            (Question::Close, 1) => {
                self.quitting = true;
                self.server.stop();
                self.sync_server(); // it may have ended while the question was open
            }
            _ => {}
        }
    }

    /// True when the window may close now.
    fn close_requested(&mut self) -> bool {
        self.flush();
        if self.server.state() == State::Stopped {
            return true;
        }
        self.ask(
            Question::Close,
            "Сервер ещё работает. Его можно оставить: при следующем запуске приложение подключится к нему снова.",
            &["Оставить работать", "Остановить и выйти", "Отмена"],
        );
        false
    }

    // ---------------------------------------------------------------- folders

    fn open_paths(&mut self) {
        self.folders.set_vec(self.config.settings.model_dirs.iter().map(SharedString::from).collect::<Vec<_>>());
        let app = self.app();
        app.set_binary(self.config.settings.binary.as_str().into());
        app.set_folder(-1);
        app.set_overlay(Overlay::Paths);
    }

    fn save_paths(&mut self) {
        let binary = self.app().get_binary();
        self.config.settings.binary = binary.trim().trim_matches('"').into();
        self.config.settings.model_dirs = self.folders.iter().map(String::from).collect();
        self.app().set_overlay(Overlay::None);
        self.save();
        self.reload();
    }
}

fn meter_view(m: monitor::Meter) -> Meter {
    Meter {
        title: m.title.into(),
        value: m.value.into(),
        detail: m.detail.into(),
        note: m.note.into(),
        line: ModelRc::new(VecModel::from(m.line)),
        second: ModelRc::new(VecModel::from(m.second)),
    }
}

/// System dialogs run their own event loop, so nothing may be borrowed while one is open.
fn pick_file(title: &str, start: &str, filter: Option<(&str, &[&str])>) -> Option<String> {
    let mut dialog = rfd::FileDialog::new().set_title(title);
    if let Some(folder) = Path::new(start).parent().filter(|p| p.is_dir()) {
        dialog = dialog.set_directory(folder);
    }
    if let Some((name, extensions)) = filter {
        dialog = dialog.add_filter(name, extensions);
    }
    dialog.pick_file().map(|p| p.to_string_lossy().into_owned())
}

fn connect(ui: &MainWindow) {
    macro_rules! on {
        ($event:ident, |$c:ident $(, $arg:ident)*| $body:expr) => {
            ui.global::<App>().$event(move |$($arg),*| { with(|$c| $body); });
        };
    }
    on!(on_search, |c, text| {
        c.search = text.into();
        c.list_models()
    });
    on!(on_select, |c, row| {
        let index = c.shown.get(row as usize).copied();
        c.show_model(index)
    });
    on!(on_refresh, |c| c.reload());
    on!(on_open_tab, |c, tab| c.open_tab(tab));
    on!(on_set_number, |c, key, n| c.set(&key, Value::Int(n.into())));
    on!(on_set_choice, |c, key, i| c.set_choice(&key, i));
    on!(on_set_switch, |c, key, v| c.set(&key, Value::Bool(v)));
    on!(on_reset, |c, key| c.reset(&key));
    on!(on_reset_all, |c| c.reset_all());
    on!(on_toggle, |c| c.toggle());
    on!(on_answer, |c, i| c.answer(i));
    on!(on_open_chat, |c| c.open_chat());
    on!(on_copy_key, |c| c.copy_with_key(|_, key| key, "Ключ скопирован"));
    on!(on_copy_opencode, |c| c.copy_opencode());
    on!(on_copy_command, |c| {
        let command = c.app().get_command();
        if c.uses_strata() && let Err(e) = c.strata_launch() {
            return c.tell(&e);
        }
        c.copy(&command, "Команда скопирована")
    });
    on!(on_copy_log, |c| {
        let text = c.log.iter().collect::<Vec<_>>().join("\n");
        c.copy(&text, "Журнал скопирован")
    });
    on!(on_open_paths, |c| c.open_paths());
    on!(on_save_paths, |c| c.save_paths());
    on!(on_remove_folder, |c, i| {
        c.folders.remove(i as usize);
        c.app().set_folder(-1)
    });

    let app = ui.global::<App>();
    app.on_trace(|points, width, height, filled| {
        let points: Vec<f32> = points.iter().collect();
        monitor::trace(&points, width, height, filled).into()
    });
    app.on_set_text(|key, text| with(|c| c.set_text(&key, &text)).unwrap_or(false));
    app.on_browse(|key| {
        let now = with(|c| c.values.text(&key).to_string()).unwrap_or_default();
        if let Some(path) = pick_file("Файл mmproj", &now, Some(("GGUF", &["gguf"]))) {
            with(|c| c.set(&key, path.into()));
        }
    });
    app.on_browse_binary(|| {
        let now = with(|c| c.app().get_binary()).unwrap_or_default();
        let filter = cfg!(windows).then_some(("llama-server", &["exe"][..]));
        if let Some(path) = pick_file("Где находится llama-server", &now, filter) {
            with(|c| c.app().set_binary(path.into()));
        }
    });
    app.on_add_folder(|| {
        if let Some(path) = rfd::FileDialog::new().set_title("Папка с моделями").pick_folder() {
            let path = SharedString::from(path.to_string_lossy().as_ref());
            with(|c| {
                if !c.folders.iter().any(|f| f == path) {
                    c.folders.push(path);
                }
            });
        }
    });
    ui.window().on_close_requested(|| match with(Controller::close_requested) {
        Some(false) => CloseRequestResponse::KeepWindowShown,
        _ => CloseRequestResponse::HideWindow,
    });
}

fn main() -> Result<(), slint::PlatformError> {
    let ui = MainWindow::new()?;
    let mut config = Config::load(default_folder());
    if config.first_run {
        config.settings.binary = llama::find_binary().map_or(String::new(), |p| p.to_string_lossy().into_owned());
        config.settings.model_dirs = llama::default_model_dirs().iter().map(|p| p.to_string_lossy().into_owned()).collect();
    }

    // many log lines in a row cause one update of the window
    let queued = Arc::new(AtomicBool::new(false));
    let server = Server::new(config.folder.clone(), move || {
        if !queued.swap(true, Ordering::AcqRel) {
            let queued = queued.clone();
            on_ui_thread(move |c| {
                queued.store(false, Ordering::Release);
                c.sync_server();
            });
        }
    });

    let controller = Controller {
        ui: ui.clone_strong(),
        config,
        pc: Machine::detect(),
        build: None,
        trouble: String::new(),
        strata: None,
        profile: None,
        models: vec![],
        shown: vec![],
        search: String::new(),
        model: None,
        values: Values::default(),
        defaults: Values::default(),
        rows: Rc::default(),
        fields: Rc::default(),
        field_params: vec![],
        choices: HashMap::new(),
        log: Rc::default(),
        folders: Rc::default(),
        server,
        state: State::Stopped,
        monitor: Monitor::new(|sample| on_ui_thread(move |c| c.measured(sample))),
        history: History::default(),
        meters: Rc::default(),
        question: Question::Notice,
        quitting: false,
        unsaved: false,
        save_timer: Timer::default(),
        notice_timer: Timer::default(),
    };
    let app = ui.global::<App>();
    app.set_models(controller.rows.clone().into());
    app.set_fields(controller.fields.clone().into());
    app.set_log(controller.log.clone().into());
    app.set_meters(controller.meters.clone().into());
    app.set_folders(controller.folders.clone().into());
    app.set_tabs(ModelRc::new(VecModel::from_iter(GROUPS.iter().chain(&["Журнал", "Нагрузка"]).map(|t| SharedString::from(*t)))));
    app.set_version(env!("CARGO_PKG_VERSION").into());
    app.set_title("Поиск моделей…".into());

    CONTROLLER.set(Some(Rc::new(RefCell::new(controller))));
    connect(&ui);
    with(|c| {
        c.show_state();
        c.reload();
        c.server.attach();
    });
    ui.run()?;
    with(Controller::flush);
    CONTROLLER.take();
    Ok(())
}
