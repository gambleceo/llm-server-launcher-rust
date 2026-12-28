//! The server controller with a stand-in for llama-server: this test program started again.
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use std::{env, thread};

use llm_server_launcher::server::{Engine, Launch, Server, State, Update, explain, parse_speed, parse_strata_speeds, port_busy, port_owner};

const PORT: &str = "LAUNCHER_TEST_PORT";
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Not a test: the body of the stand-in server.
#[test]
#[ignore]
fn stand_in() {
    let Ok(port) = env::var(PORT) else { return };
    if port == "job" || port == "parent" {
        println!("10%\r55%\r100%");
        if port == "job" {
            std::process::exit(0);
        }
        // a step of the job in a process of its own
        let next = free_port().to_string();
        let args = ["--exact", "stand_in", "--ignored", "--nocapture"];
        let mut child = std::process::Command::new(env::current_exe().unwrap()).args(args).env(PORT, &next).spawn().unwrap();
        println!("child {next}");
        child.wait().unwrap();
        return;
    }
    if port == "fail" {
        println!("error loading model: unknown model architecture: 'x'");
        std::process::exit(1);
    }
    thread::sleep(Duration::from_millis(300));
    let listener = TcpListener::bind(("127.0.0.1", port.parse().unwrap())).unwrap();
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.read(&mut [0; 512]);
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        println!("prompt eval time =      10.00 ms /    20 tokens (    0.50 ms per token,   900.50 tokens per second)");
        println!("       eval time =      10.00 ms /    20 tokens (    0.50 ms per token,    45.25 tokens per second)");
    }
}

fn start(server: &Server, port: &str) -> u16 {
    let number = port.parse().unwrap_or(1);
    launch(server, port, number);
    number
}

fn stand_in_launch(port: u16) -> Launch {
    let args = ["--exact", "stand_in", "--ignored", "--nocapture"].map(String::from).into();
    Launch { program: env::current_exe().unwrap(), args, folder: None, port, engine: Engine::Llama }
}

fn launch(server: &Server, port: &str, number: u16) {
    // the stand-in inherits the variable; tests in this file run one at a time
    unsafe { env::set_var(PORT, port) };
    server.start(&stand_in_launch(number), "/m.gguf", "M").unwrap();
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn wait(server: &Server, what: &str, done: impl Fn(&Update) -> bool) -> Update {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let update = server.update();
        if done(&update) {
            return update;
        }
        assert!(Instant::now() < deadline, "timed out: {what}");
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn starts_reports_speed_and_stops() {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let server = Server::new(dir.path().into(), || {});
    let port = start(&server, &free_port().to_string());
    assert_eq!(server.state(), State::Starting);
    wait(&server, "running", |u| u.state == State::Running);
    wait(&server, "speeds", |u| u.speeds == (900.5, 45.25));
    assert!(port_busy(port));
    assert_eq!(port_owner(port).unwrap().0, server.update().run.unwrap().pid);
    server.stop();
    let end = wait(&server, "stopped", |u| u.state == State::Stopped);
    assert!(end.failure.is_none() && end.run.is_none());
    assert!(!port_busy(port) && !dir.path().join("running.json").exists());
}

#[test]
fn a_new_launcher_picks_up_the_running_server() {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let first = Server::new(dir.path().into(), || {});
    let port = start(&first, &free_port().to_string());
    wait(&first, "running", |u| u.state == State::Running);

    let second = Server::new(dir.path().into(), || {});
    assert!(second.attach());
    let update = wait(&second, "attached", |u| u.state == State::Running);
    assert_eq!(update.run.unwrap().model, "/m.gguf");
    second.stop();
    assert!(second.wait_stopped(Duration::from_secs(12)) || first.wait_stopped(Duration::from_secs(1)));
    assert!(!port_busy(port));
    assert!(!second.attach());
}

#[test]
fn a_stale_record_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let record = dir.path().join("running.json");
    let pid = std::process::id(); // alive, but started at another time
    std::fs::write(&record, format!(r#"{{"pid":{pid},"started":1,"port":1,"model":"","name":""}}"#)).unwrap();
    assert!(!Server::new(dir.path().into(), || {}).attach());
    assert!(!record.exists());
}

#[test]
fn a_failed_start_is_explained() {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let server = Server::new(dir.path().into(), || {});
    start(&server, "fail");
    let failure = wait(&server, "failure", |u| u.failure.is_some()).failure.unwrap();
    assert!(failure.contains("при запуске (код 1)") && failure.contains("Обнови llama.cpp"), "{failure}");
    assert_eq!(server.state(), State::Stopped);
    assert!(server.start(&Launch { program: PathBuf::from("no-such-program"), ..stand_in_launch(1) }, "", "").is_err());
    assert_eq!(server.state(), State::Stopped);
}

#[test]
fn a_job_ends_quietly_and_takes_its_steps_along() {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let server = Server::new(dir.path().into(), || {});
    launch(&server, "job", 0);
    let lines = Mutex::new(vec![]);
    wait(&server, "done", |u| {
        lines.lock().unwrap().extend(u.lines.clone());
        assert!(u.failure.is_none());
        u.done
    });
    assert!(lines.lock().unwrap().contains(&"100%".to_string()));

    launch(&server, "parent", 0);
    let step = Mutex::new(0);
    wait(&server, "the step", |u| {
        if let Some(port) = u.lines.iter().find_map(|l| l.strip_prefix("child ")) {
            *step.lock().unwrap() = port.parse().unwrap();
        }
        let port = *step.lock().unwrap();
        port != 0 && port_busy(port)
    });
    server.stop();
    let end = wait(&server, "stopped", |u| u.state == State::Stopped);
    assert!(!end.done && end.failure.is_none());
    thread::sleep(Duration::from_millis(200));
    assert!(!port_busy(*step.lock().unwrap()));
}

#[test]
fn log_lines() {
    let lines = ["ggml_vulkan: ErrorOutOfDeviceMemory".to_string(), "error: other".to_string()];
    assert!(explain(&lines).unwrap().contains("памяти"));
    assert_eq!(explain(&lines[1..]).unwrap(), "error: other");
    let logged = ["0.00.149.525 E init: K cache type q8_0 does not fit", "0.00.172.837 E srv  run: exiting due to error"];
    assert_eq!(explain(&logged.map(String::from)).unwrap(), "init: K cache type q8_0 does not fit");
    assert_eq!(explain(&["all good".into()]), None);
    assert_eq!(parse_speed("slot print_timing: id  0 |  eval time =  1256.90 ms / 24 tokens ( 54.65 ms per token, 18.30 tokens per second)"), Some((false, 18.3)));
    let answer = "strata serve: prompt 10388 tokens = 0 reused + 10388 read in 5141 ms (2020.7 tok/s), 34 generated in 471 ms (72.2 tok/s), drafts accepted 12 of 31";
    assert_eq!(parse_strata_speeds(answer), Some((2020.7, 72.2)));
    assert_eq!(parse_speed("total time = 4003.63 ms / 2072 tokens"), None);
}
